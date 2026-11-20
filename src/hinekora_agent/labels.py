"""Hindsight labels: what the player turned out to be doing, read from the stream.

Every tick gets one of two commands. BREAK: the player is within reach of a block they go on
to finish mining, and stays within reach until it breaks. GO: everything else; the goal is
where the player turned out to be a few blocks further on, a carrot on a stick along the path
they took. Code that plays the policy gives the same two commands: a point a few blocks along
a planned path, then the block once it is within reach.
"""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from .geometry import EYE, EYE_SNEAKING
from .world import bare

GO, BREAK = 1, 2
REACH = 5.0  # blocks from the eye to the block's centre
BREAK_LEAD = 100  # ticks: a BREAK starts at most this long before the block goes
CARROT = 6.0  # blocks ahead along the player's own path
CARROT_TICKS = 40  # two seconds: a player who waits and then walks is waiting now, not walking


@dataclass(frozen=True)
class Goal:
    command: int
    point: tuple[float, float, float]  # GO: the feet position to reach; BREAK: the block's centre
    block: tuple[int, int, int] | None = None
    kind: str = ""  # BREAK: the block id


@dataclass(frozen=True)
class Break:
    """The player finished mining a block on this tick."""

    tick: int
    pos: tuple[int, int, int]
    kind: str  # block id before it broke


def find_breaks(ticks: Iterable[dict]) -> list[Break]:
    """A block changes while it was the one being dug the tick before, and it is no longer what it was.

    Another player finishing the same block at that instant is counted too; rare, and the
    behaviour up to it was still the player going for that block.
    """
    breaks: list[Break] = []
    digging: tuple[int, int, int] | None = None
    kind: str | None = None
    for index, tick in enumerate(ticks):
        if digging is not None and kind is not None:
            for event in tick.get("ev", ()):
                if event["k"] == "blk" and tuple(event["b"]) == digging and bare(event["id"]) != kind:
                    breaks.append(Break(index, digging, kind))
                    break
        dig, look = tick.get("dig"), tick.get("look")
        if dig and "auto" not in tick:
            digging = tuple(dig["b"])
            kind = bare(look["id"]) if look and look.get("b") == dig["b"] else None
        else:
            digging = kind = None
    return breaks


def slim(ticks: Iterable[dict]) -> list[dict]:
    """The few fields the labels are read from, so a whole session fits in memory."""
    out = []
    for tick in ticks:
        kept = {key: tick[key] for key in ("p", "snk", "dig", "look", "auto") if key in tick}
        kept["ev"] = [event for event in tick.get("ev", ()) if event["k"] in ("blk", "world", "gap")]
        out.append(kept)
    return out


def find_goals(ticks: list[dict], breaks: list[Break]) -> list[Goal | None]:
    """One goal per tick; None where there is no player."""
    count = len(ticks)
    pos = np.full((count, 3), np.nan)
    eye = np.full((count, 3), np.nan)
    episode = np.zeros(count, dtype=np.int64)
    current = 0
    for index, tick in enumerate(ticks):
        current += sum(event["k"] in ("world", "gap") for event in tick["ev"])
        episode[index] = current
        if "p" in tick:
            pos[index] = tick["p"]
            eye[index] = pos[index] + (0.0, EYE_SNEAKING if tick.get("snk") else EYE, 0.0)
    here = ~np.isnan(pos[:, 0])
    goals: list[Goal | None] = [None] * count
    breaking = np.zeros(count, dtype=bool)
    previous = 0
    for found in breaks:
        centre = np.array(found.pos) + 0.5
        start, low = found.tick, max(found.tick - BREAK_LEAD, previous)
        while (start > low and episode[start - 1] == episode[found.tick - 1]
               and np.linalg.norm(eye[start - 1] - centre) <= REACH):  # fmt: skip
            start -= 1
        goal = Goal(BREAK, tuple(centre.tolist()), found.pos, found.kind)
        for index in range(start, found.tick):
            goals[index] = goal
        breaking[start : found.tick] = True
        previous = found.tick
    target = _carrots(pos, here, episode, breaking)
    for index in np.flatnonzero(here & ~breaking).tolist():
        goals[index] = Goal(GO, tuple(pos[target[index]].tolist()))
    return goals


def _carrots(pos: np.ndarray, here: np.ndarray, episode: np.ndarray, breaking: np.ndarray) -> np.ndarray:
    """Per tick, the later tick whose position is the goal: the first one CARROT blocks away, or where
    the walk ends sooner (the player stops, starts on a block, or the episode is over)."""
    count = len(pos)
    index = np.arange(count)
    limit = np.empty(count, dtype=np.int64)
    end = count - 1
    for i in range(count - 1, -1, -1):
        if i == count - 1 or not here[i + 1] or episode[i + 1] != episode[i]:
            end = i
        elif breaking[i + 1] and not breaking[i]:
            end = i + 1  # where the player stood to mine is where this walk was going
        limit[i] = min(end, i + CARROT_TICKS)
    target, found = limit.copy(), np.zeros(count, dtype=bool)
    with np.errstate(invalid="ignore"):
        for ahead in range(1, CARROT_TICKS + 1):
            later = np.minimum(index + ahead, count - 1)
            far = ~found & (index + ahead <= limit) & (np.linalg.norm(pos[later] - pos, axis=1) >= CARROT)
            target[far] = later[far]
            found |= far
    return target
