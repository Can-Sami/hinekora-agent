"""Hindsight labels: what the player turned out to be doing, read from the stream.

Every tick gets one of three commands. BREAK: the player is within reach of a block they go on
to finish mining, and stays within reach until it breaks. WARP: the player is about to teleport
with the Aspect of the Void; the goal is where they land. GO: everything else; the goal is
where the player turned out to be a few blocks further on, a carrot on a stick along the path
they took. Code that plays the policy gives the same commands: a point a few blocks along a
planned path, a place further down it to teleport to, then the block once it is within reach.
"""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from .geometry import EYE, EYE_SNEAKING
from .world import bare

GO, BREAK, WARP = 1, 2, 3
WARP_ITEM = "ASPECT_OF_THE_VOID"
WARP_LEAD = 20  # ticks before the click that are already about the teleport: taking the item out, aiming
WARP_LAG = 8  # ticks the server may take to answer the click
WARP_JUMP = 3.0  # blocks in one tick that only a teleport covers
REACH = 5.0  # blocks from the eye to the block's centre
BREAK_LAG = 6  # ticks the server may take to take away a block that has had its hits
BREAK_LEAD = 100  # ticks: a BREAK starts at most this long before the block goes
CARROT = 6.0  # blocks ahead along the player's own path
CARROT_TICKS = 40  # two seconds: a player who waits and then walks is waiting now, not walking
FAR = 20.0  # blocks: where the walk is heading beyond the carrot, teleports and all
FAR_TICKS = 100


@dataclass(frozen=True)
class Goal:
    command: int
    point: tuple[float, float, float]  # GO, WARP: the feet position to reach; BREAK: the block's centre
    block: tuple[int, int, int] | None = None
    kind: str = ""  # BREAK: the block id


@dataclass(frozen=True)
class Break:
    """The player finished mining a block on this tick."""

    tick: int
    pos: tuple[int, int, int]
    kind: str  # block id before it broke


def find_breaks(ticks: Iterable[dict]) -> list[Break]:
    """A block the player was digging changes into something else, on the next tick or a few later.

    The server takes the block away a moment after it has had enough hits, and a player who knows how
    long theirs take is on the next one by then: in a mineshaft three blocks in ten go after the
    crosshair has left them. The break is where the player left it, one tick after the last dig.

    Another player finishing the same block at that instant is counted too; rare, and the
    behaviour up to it was still the player going for that block.
    """
    breaks: list[Break] = []
    dug: dict[tuple[int, int, int], tuple[int, str]] = {}  # block -> the last tick it was dug on, what it was
    for index, tick in enumerate(ticks):
        for event in tick.get("ev", ()):
            if event["k"] == "blk" and (seen := dug.pop(tuple(event["b"]), None)):
                if index - seen[0] <= BREAK_LAG and bare(event["id"]) != seen[1]:
                    breaks.append(Break(seen[0] + 1, tuple(event["b"]), seen[1]))
        dig, look = tick.get("dig"), tick.get("look")
        if dig and "auto" not in tick and look and look.get("b") == dig["b"]:
            dug[tuple(dig["b"])] = (index, bare(look["id"]))
        if index % 200 == 0:
            dug = {block: seen for block, seen in dug.items() if index - seen[0] <= BREAK_LAG}
    return sorted(breaks, key=lambda found: found.tick)


def slim(ticks: Iterable[dict]) -> list[dict]:
    """The few fields the labels are read from, so a whole session fits in memory."""
    out = []
    for tick in ticks:
        kept = {key: tick[key] for key in ("p", "snk", "dig", "look", "auto") if key in tick}
        kept["use"] = "use" in tick.get("km", ())
        kept["ev"] = [event for event in tick.get("ev", ()) if event["k"] in ("blk", "world", "gap", "held")]
        out.append(kept)
    return out


@dataclass(frozen=True)
class Warp:
    """The player clicked the Aspect of the Void on `click` and stood somewhere else from `land` on."""

    click: int
    land: int


def find_warps(ticks: list[dict]) -> list[Warp]:
    """Clicks with the teleport item in hand that were followed by a jump no walk could make.

    A click that moved nobody (no mana, a wall in the face) is not one: nothing shows what it was for."""
    warps: list[Warp] = []
    holding, was_down, last = False, False, -1
    for index, tick in enumerate(ticks):
        for event in tick["ev"]:
            if event["k"] == "held":
                holding = (event["v"] or {}).get("sb") == WARP_ITEM
        down = tick["use"] and "p" in tick
        if down and not was_down and holding and "auto" not in tick and index > last:
            for after in range(index, min(index + WARP_LAG, len(ticks) - 1)):
                here, there = ticks[after], ticks[after + 1]
                if "p" not in here or "p" not in there or any(e["k"] in ("world", "gap") for e in there["ev"]):
                    break
                if np.linalg.norm(np.subtract(there["p"], here["p"])) > WARP_JUMP:
                    warps.append(Warp(index, after + 1))
                    last = after
                    break
        was_down = down
    return warps


def find_goals(ticks: list[dict], breaks: list[Break], warps: list[Warp] = ()) -> list[Goal | None]:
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
    taken = np.zeros(count, dtype=bool)  # ticks that are about a block or a teleport, not a walk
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
        taken[start : found.tick] = True
        previous = found.tick
    previous = 0
    for warp in warps:  # a block being mined keeps its ticks
        goal = Goal(WARP, tuple(pos[warp.land].tolist()))
        start = max(warp.click - WARP_LEAD, previous)
        while start < warp.click and (episode[start] != episode[warp.click] or not here[start]):
            start += 1
        for index in range(start, warp.land):
            if not taken[index] and here[index]:
                goals[index] = goal
        taken[start : warp.land] = True  # no walk's goal lies beyond a teleport
        previous = warp.land
    target = _carrots(pos, here, episode, taken)
    for index in np.flatnonzero(here & ~taken).tolist():
        goals[index] = Goal(GO, tuple(pos[target[index]].tolist()))
    return goals


def find_far(ticks: list[dict], goals: list[Goal | None]) -> list[tuple[float, float, float] | None]:
    """Per tick of a walk, where the player was `FAR` blocks on or five seconds later, whichever came first,
    however they got there. With this beside the carrot, walking or teleporting is the policy's to choose."""
    count = len(ticks)
    pos = np.full((count, 3), np.nan)
    episode = np.zeros(count, dtype=np.int64)
    current = 0
    for index, tick in enumerate(ticks):
        current += sum(event["k"] in ("world", "gap") for event in tick["ev"])
        episode[index] = current
        if "p" in tick:
            pos[index] = tick["p"]
    here = ~np.isnan(pos[:, 0])
    mining = np.array([goal is not None and goal.command == BREAK for goal in goals])
    target = _carrots(pos, here, episode, mining, FAR, FAR_TICKS)
    return [tuple(pos[target[i]].tolist()) if here[i] and not mining[i] else None for i in range(count)]


def _carrots(pos: np.ndarray, here: np.ndarray, episode: np.ndarray, breaking: np.ndarray,
             distance: float = CARROT, within: int = CARROT_TICKS) -> np.ndarray:  # fmt: skip
    """Per tick, the later tick whose position is the goal: the first one `distance` blocks away, or where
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
        limit[i] = min(end, i + within)
    target, found = limit.copy(), np.zeros(count, dtype=bool)
    with np.errstate(invalid="ignore"):
        for ahead in range(1, within + 1):
            later = np.minimum(index + ahead, count - 1)
            far = ~found & (index + ahead <= limit) & (np.linalg.norm(pos[later] - pos, axis=1) >= distance)
            target[far] = later[far]
            found |= far
    return target
