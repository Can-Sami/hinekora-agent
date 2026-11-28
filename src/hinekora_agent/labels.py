"""Hindsight labels: what the player turned out to be doing, read from the stream.

Every tick gets one of three commands. BREAK: the player is within reach of a block they go on
to finish mining, and stays within reach until it breaks. WARP: the player is about to teleport
with the Aspect of the Void; the goal is where they land. GO: everything else; the goal is
where the player turned out to be a few blocks further on, a carrot on a stick along the path
they took. Code that plays the policy gives the same commands: a point a few blocks along a
planned path, a place further down it to teleport to, then the block once it is within reach.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from .geometry import EYE, EYE_SNEAKING
from .world import bare

GO, BREAK, WARP, ATTACK, USE = 1, 2, 3, 4, 5
# what a command is made of, so a new one shares what it has in common with the others: BREAK and ATTACK are
# both "left-click it until it is gone", WARP and USE both "right-click with this item"
VERB = {GO: 1, BREAK: 2, ATTACK: 2, WARP: 3, USE: 3}  # 1 go, 2 hit, 3 use
NOTHING, POINT, BLOCK, ENTITY = 0, 1, 2, 3  # what the command is aimed at
WARP_ITEM = "ASPECT_OF_THE_VOID"
# items known to teleport, and how far each carries (blocks from the eye, as the recordings have it). In the
# labels any other item is one too in a session where it does so time and again, see `find_warps`; code that
# plans has only this to go by
WARP_REACH = {WARP_ITEM: 12.0, "ASPECT_OF_THE_END": 8.0}
WARP_PROOF = 3  # jumps after its clicks, and a fifth of its clicks, before an item not named above counts
ATTACK_LEAD = 20  # ticks before a hit that are already about it: turning to the mob, closing in
ATTACK_GAP = 30  # ticks between two hits on one mob that are still the same fight
USE_LEAD = 10  # ticks before a right-click that are already about it: taking the item out
NOT_MOBS = ("player", "armor_stand", "item", "item_frame", "minecart", "painting", "interaction")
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
    slot: int = -1  # the hotbar slot to do it with (the drill, the sword, the item to click); -1: whatever is held
    entity: int | None = None  # ATTACK, or a USE on a mob or an NPC: its id; where it is comes from the tick
    # BREAK, or a USE on a block: where to stand for it (feet), a place it can be hit from. The player gets
    # there without it ever being a command of its own; None leaves it to the policy
    stand: tuple[float, float, float] | None = None

    @property
    def target(self) -> int:
        if self.entity is not None:
            return ENTITY
        if self.block is not None:
            return BLOCK
        return NOTHING if self.command == USE else POINT


@dataclass(frozen=True)
class Break:
    """The player finished mining a block on this tick."""

    tick: int
    pos: tuple[int, int, int]
    kind: str  # block id before it broke
    slot: int = -1  # the hotbar slot it was mined with
    stood: tuple[float, float, float] | None = None  # where the player stood on its last hit


def find_breaks(ticks: Iterable[dict]) -> list[Break]:
    """A block the player was digging changes into something else, on the next tick or a few later.

    The server takes the block away a moment after it has had enough hits, and a player who knows how
    long theirs take is on the next one by then: in a mineshaft three blocks in ten go after the
    crosshair has left them. The break is where the player left it, one tick after the last dig.

    Another player finishing the same block at that instant is counted too; rare, and the
    behaviour up to it was still the player going for that block.
    """
    breaks: list[Break] = []
    # block -> the last tick it was dug on, what it was, the slot it was dug with, where the player stood
    dug: dict[tuple[int, int, int], tuple] = {}
    for index, tick in enumerate(ticks):
        for event in tick.get("ev", ()):
            if event["k"] == "blk" and (seen := dug.pop(tuple(event["b"]), None)):
                if index - seen[0] <= BREAK_LAG and bare(event["id"]) != seen[1]:
                    breaks.append(Break(seen[0] + 1, tuple(event["b"]), *seen[1:]))
        dig, look = tick.get("dig"), tick.get("look")
        if dig and "auto" not in tick and look and look.get("b") == dig["b"]:
            stood = tuple(tick["p"]) if "p" in tick else None
            dug[tuple(dig["b"])] = (index, bare(look["id"]), tick.get("slot", -1), stood)
        if index % 200 == 0:
            dug = {block: seen for block, seen in dug.items() if index - seen[0] <= BREAK_LAG}
    return sorted(breaks, key=lambda found: found.tick)


def slim(ticks: Iterable[dict]) -> list[dict]:
    """The few fields the labels are read from, so a whole session fits in memory."""
    out = []
    for tick in ticks:
        kept = {key: tick[key] for key in ("p", "r", "snk", "dig", "look", "auto", "slot") if key in tick}
        kept["use"] = "use" in tick.get("km", ())
        kept["atk"] = "attack" in tick.get("km", ())
        kept["ev"] = [event for event in tick.get("ev", ())
                      if event["k"] in ("blk", "world", "gap", "held", "screen")]  # fmt: skip
        out.append(kept)
    return out


@dataclass(frozen=True)
class Warp:
    """The player clicked an item that teleports on `click` and stood somewhere else from `land` on."""

    click: int
    land: int
    slot: int = -1  # the hotbar slot the item was in
    item: str = field(default="", compare=False)  # what it was


@dataclass(frozen=True)
class Fight:
    """The player hit one mob from `first` to `last`, a click each time, with what was in `slot`."""

    first: int
    last: int
    entity: int
    kind: str  # the mob's type
    slot: int
    hits: int = 1


@dataclass(frozen=True)
class Use:
    """The player right-clicked on this tick with the item in `slot`, at a block, a mob or nothing."""

    tick: int
    slot: int
    item: str
    block: tuple[int, int, int] | None = None
    kind: str = ""
    entity: int | None = None


def find_fights(ticks: list[dict]) -> list[Fight]:
    """Left-clicks on a mob, a click that begins with the crosshair on it; clicks on the same mob with no
    long gap between are one fight. Holding the button while the view sweeps over a mob is not a hit: mining
    does that all day. Players and name tags are left out, and so is whatever a macro clicked."""
    fights: list[Fight] = []
    was_down, screen = False, False
    for index, tick in enumerate(ticks):
        for event in tick["ev"]:
            if event["k"] == "screen":
                screen = event["v"] is not None
        down = tick["atk"] and "p" in tick and not screen
        look = tick.get("look") or {}
        if down and not was_down and "e" in look and look.get("t") not in NOT_MOBS and "auto" not in tick:
            last = fights[-1] if fights else None
            if last and last.entity == look["e"] and index - last.last <= ATTACK_GAP:
                fights[-1] = Fight(last.first, index, last.entity, last.kind, last.slot, last.hits + 1)
            else:
                fights.append(Fight(index, index, look["e"], look.get("t", ""), tick.get("slot", -1)))
        was_down = down
    return fights


def find_uses(ticks: list[dict], warps: list[Warp] = ()) -> list[Use]:
    """Right-clicks that are not a teleport: an ability, a menu item, an NPC, a chest. What the click was at
    is what the crosshair was on; a click at nothing is still a click with that item."""
    teleports = {warp.click for warp in warps}
    teleporting = {*WARP_REACH, *(warp.item for warp in warps)}  # their clicks that moved nobody are no USE either
    uses: list[Use] = []
    held, was_down, screen = "", False, False
    for index, tick in enumerate(ticks):
        for event in tick["ev"]:
            if event["k"] == "held":
                item = event["v"] or {}
                held = item.get("sb") or item.get("id") or ""
            elif event["k"] == "screen":
                screen = event["v"] is not None
        down = tick["use"] and "p" in tick and not screen
        if down and not was_down and "auto" not in tick and index not in teleports and held not in teleporting:
            look = tick.get("look") or {}
            block = tuple(look["b"]) if "b" in look else None
            uses.append(Use(index, tick.get("slot", -1), held, block, bare(look.get("id", "")) if block else "",
                            look.get("e")))  # fmt: skip
        was_down = down
    return uses


def find_warps(ticks: list[dict]) -> list[Warp]:
    """Right-clicks with an item that teleports which were followed by a jump no walk could make.

    A click that moved nobody (no mana, a wall in the face) is not one: nothing shows what it was for. Which
    items teleport is read off the session, not a list of names: one that is followed by such a jump
    `WARP_PROOF` times, on a fifth of its clicks or more, is one. The ones named in `WARP_REACH` are without
    that; a drill clicked once as the server set the player back is not."""
    found: list[Warp] = []
    clicks: dict[str, int] = {}
    held, was_down, last = "", False, -1
    for index, tick in enumerate(ticks):
        for event in tick["ev"]:
            if event["k"] == "held":
                item = event["v"] or {}
                held = item.get("sb") or item.get("id") or ""
        down = tick["use"] and "p" in tick
        if down and not was_down and held and "auto" not in tick:
            clicks[held] = clicks.get(held, 0) + 1
            for after in range(index, min(index + WARP_LAG, len(ticks) - 1)) if index > last else ():
                here, there = ticks[after], ticks[after + 1]
                if "p" not in here or "p" not in there or any(e["k"] in ("world", "gap") for e in there["ev"]):
                    break
                if np.linalg.norm(np.subtract(there["p"], here["p"])) > WARP_JUMP:
                    found.append(Warp(index, after + 1, tick.get("slot", -1), held))
                    last = after
                    break
        was_down = down
    jumps: dict[str, int] = {}
    for warp in found:
        jumps[warp.item] = jumps.get(warp.item, 0) + 1
    teleporting = {item for item, count in jumps.items()
                   if item in WARP_REACH or (count >= WARP_PROOF and count >= 0.2 * clicks[item])}  # fmt: skip
    return [warp for warp in found if warp.item in teleporting]


def find_goals(ticks: list[dict], breaks: list[Break], warps: list[Warp] = (), fights: list[Fight] = (),
               uses: list[Use] = ()) -> list[Goal | None]:  # fmt: skip
    """One goal per tick; None where there is no player. A block being mined keeps its ticks from a teleport
    or a fight; a right-click takes the few ticks before it from anything but a teleport."""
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
        goal = Goal(BREAK, tuple(centre.tolist()), found.pos, found.kind, found.slot, stand=found.stood)
        for index in range(start, found.tick):
            goals[index] = goal
        taken[start : found.tick] = True
        previous = found.tick
    previous = 0
    for warp in warps:  # a block being mined keeps its ticks
        goal = Goal(WARP, tuple(pos[warp.land].tolist()), slot=warp.slot)
        start = max(warp.click - WARP_LEAD, previous)
        while start < warp.click and (episode[start] != episode[warp.click] or not here[start]):
            start += 1
        for index in range(start, warp.land):
            if not taken[index] and here[index]:
                goals[index] = goal
        taken[start : warp.land] = True  # no walk's goal lies beyond a teleport
        previous = warp.land
    previous = 0
    for fight in fights:  # where the mob is comes from each tick: it moves
        goal = Goal(ATTACK, tuple(pos[fight.first].tolist()), kind=fight.kind, slot=fight.slot, entity=fight.entity)
        start = max(fight.first - ATTACK_LEAD, previous)
        for index in range(start, fight.last):
            if not taken[index] and here[index] and episode[index] == episode[fight.first]:
                goals[index] = goal
        taken[start : fight.last] = True  # the walk before it ends where the fight began
        previous = fight.last
    claimed = taken.copy()
    for use in uses:
        point = tuple(v + 0.5 for v in use.block) if use.block else tuple(pos[use.tick].tolist())
        stand = tuple(pos[use.tick].tolist()) if use.block or use.entity is not None else None
        goal = Goal(USE, point, use.block, use.kind, use.slot, use.entity, stand)
        for index in range(max(use.tick - USE_LEAD, 0), use.tick):
            warping = goals[index] is not None and goals[index].command == WARP
            if here[index] and episode[index] == episode[use.tick] and not warping:
                goals[index] = goal
                claimed[index] = True
                taken[index] |= goal.target != NOTHING  # a walk up to a chest ends there; an ability stops no walk
    target = _carrots(pos, here, episode, taken)
    for index in np.flatnonzero(here & ~claimed).tolist():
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
