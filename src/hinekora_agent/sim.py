"""A stand-in for the game, to watch a policy play without one.

It starts from a moment in a recorded session: the world as it was, the player where they stood.
From there the policy's inputs move a player with vanilla walking physics, turn the view, and
break a wanted block after it has been hit for long enough. Each tick comes out as a recorder
line, so the policy sees it through the same code as in the game.

It is not the game. Every block but a pane is a whole cube to the crosshair, nobody else is there, items do nothing and
nothing fights back. It answers "does the policy get to the block and mine it", not "is it safe".
"""

import copy
import itertools
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import geometry as geo
from .dataset import MINUTE, VAL_EVERY
from .features import Extractor
from .labels import find_breaks, slim
from .live import ALIASES, WARM_UP, Decode, Live, teleporter
from .model import Policy
from .session import load_meta, read_ticks
from .world import World

HALF, HEIGHT = 0.3, 1.8
GRAVITY, DRAG = 0.08, 0.98
SLIP = 0.6 * 0.91  # what is left of the speed after a tick on the ground
REACH = 4.5
STEP = 0.6  # blocks a walker goes up without jumping
# blocks the Aspect of the Void carries. Over the 1543 teleports recorded the landing is 11.7 blocks from the
# eye in the middle and 12.6 at most (95%): it was 10 here, so every simulated teleport fell two blocks short
WARP_RANGE = 12.0
WARP_LAG = 3  # ticks before the server answers the click, as in the recordings
GONE = "minecraft:bedrock"  # what Hypixel leaves where an ore was
TRAVEL_MAX = 80.0  # blocks: further than this the player did not get there on foot
AHEAD = 12.0  # blocks ahead on the route that the destination is kept, as the guide's next point is
LEAD = 20  # real ticks the policy watches before it takes over


@dataclass
class Player:
    pos: np.ndarray
    yaw: float
    pitch: float
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    on_ground: bool = True
    slot: int = 0


class Sim:
    def __init__(self, world: World, player: Player, breakable: tuple[str, ...], speed: float = 0.1,
                 break_ticks: int = 15, warp_slot: int = -1, warp_range: float = WARP_RANGE) -> None:  # fmt: skip
        self.world, self.player, self.breakable = world, player, set(breakable)
        self.warp_slot = warp_slot  # the hotbar slot of the teleport item, -1 without one
        self.warp_range = warp_range  # blocks it carries: 12 for the Aspect of the Void, 8 for that of the End
        self.warp_at = -1
        self.use_down = False
        self.warped = 0
        self.speed, self.break_ticks = speed, break_ticks
        self.digging: tuple[int, int, int] | None = None
        self.hits = 0
        self.broken = 0
        self.time = 0
        self.sneaking = False

    def _top(self, low: np.ndarray, high: np.ndarray) -> float | None:
        """The highest surface of any block reaching into the box, None if it is empty. A block stands as high in
        its cell as its shape says: a layer of snow a little, a slab half."""
        tall, top = self.world.height(), None
        spans = (range(int(np.floor(a)), int(np.floor(b)) + 1) for a, b in zip(low, high, strict=True))
        for cell in itertools.product(*spans):
            surface = cell[1] + tall[self.world.block(*cell)]
            if surface > low[1] + 1e-9 and surface > cell[1]:
                top = surface if top is None else max(top, surface)
        return top

    def _under(self, pos: np.ndarray) -> float | None:
        return self._top(pos - (HALF, 0.0, HALF), pos + (HALF, HEIGHT, HALF) - 1e-9)

    def _blocked(self, pos: np.ndarray) -> bool:
        return self._under(pos) is not None

    def _move(self) -> bool:
        """One tick of motion, an axis at a time; True if a wall stopped it."""
        player, hit_wall = self.player, False
        for axis in (1, 0, 2):
            step = np.zeros(3)
            step[axis] = player.vel[axis]
            surface = self._under(player.pos + step)
            if surface is None:
                player.pos = player.pos + step
                if axis == 1:
                    player.on_ground = False
                continue
            if axis == 1:
                player.on_ground = player.vel[1] < 0
                if player.on_ground:
                    player.pos[1] = surface
            elif player.on_ground and surface - player.pos[1] <= STEP and not self._blocked(
                player.pos + step + (0.0, surface - player.pos[1], 0.0)
            ):
                player.pos = player.pos + step  # low enough to walk up: a slab, the next layer of snow
                player.pos[1] = surface
                continue
            else:
                hit_wall = True  # stop flush against it, not a step short
                edge = player.pos[axis] + step[axis] + np.sign(step[axis]) * HALF
                player.pos[axis] = np.floor(edge) + (1 if step[axis] < 0 else 0) - np.sign(step[axis]) * (HALF + 1e-7)
            player.vel[axis] = 0.0
        return hit_wall

    def _look(self) -> dict | None:
        player = self.player
        eye = player.pos + (0.0, geo.EYE_SNEAKING if self.sneaking else geo.EYE, 0.0)  # sneaking lowers the eye
        heading = geo.direction(np.array(player.yaw), np.array(player.pitch))
        found = self.world.sight(eye, heading, REACH)
        if found is None:
            return None
        cell, block, distance = found
        return {"b": list(cell), "id": self.world.names[block], "f": "north", "d": round(distance, 2)}

    def _warp(self) -> list[float] | None:
        """The teleport: straight ahead from the eye until something solid or the item's range, feet on the
        middle of the last cell with room for a player. None if that is where they already are."""
        player, air = self.player, self.world.open()
        eye = player.pos + (0.0, geo.EYE, 0.0)
        heading = geo.direction(np.array(player.yaw), np.array(player.pitch))
        landing = None
        for distance in np.arange(0.25, self.warp_range + 0.01, 0.25):
            cell = [int(v) for v in np.floor(eye + heading * distance)]
            if not air[self.world.block(*cell)]:
                break
            if air[self.world.block(cell[0], cell[1] + 1, cell[2])]:
                landing = cell
        if landing is None or landing == [int(v) for v in np.floor(player.pos)]:
            return None
        player.pos = np.array(landing, dtype=np.float64) + (0.5, 0.0, 0.5)
        player.vel = np.zeros(3)
        self.warped += 1
        return [float(v) for v in player.pos]

    def tick(self, action: dict) -> dict:
        """Plays one tick with the given keys, turn and slot; returns the recorder line for it."""
        player, keys = self.player, set(action.get("keys", ()))
        # the first tick clears what the recording left behind: nobody else is here, no screen is open
        events = [] if self.time else [{"k": "ents", "v": []}, {"k": "screen", "v": None}]
        player.yaw += action.get("yaw", 0.0)
        player.pitch = float(np.clip(player.pitch + action.get("pitch", 0.0), -90.0, 90.0))
        player.slot = action.get("slot", player.slot)
        if "use" in keys and not self.use_down and player.slot == self.warp_slot and self.warp_at < self.time:
            self.warp_at = self.time + WARP_LAG
        self.use_down = "use" in keys
        if self.warp_at == self.time and (landed := self._warp()):
            events.append({"k": "tp", "p": landed, "from": [0, 0, 0], "yaw": player.yaw, "pitch": player.pitch})
        sneak = self.sneaking = "sneak" in keys
        forward = ("fwd" in keys) - ("back" in keys)
        strafe = ("left" in keys) - ("right" in keys)
        push = np.array([strafe, forward], dtype=np.float64) * 0.98 * (0.3 if sneak else 1.0)
        if push @ push > 1.0:
            push /= np.linalg.norm(push)
        sprint = "sprint" in keys and forward > 0 and not sneak
        grounded = player.on_ground
        a = np.radians(player.yaw)
        if "jump" in keys and grounded:
            player.vel[1] = 0.42
            if sprint:
                player.vel[[0, 2]] += (-np.sin(a) * 0.2, np.cos(a) * 0.2)
        power = self.speed * (1.3 if sprint else 1.0) if grounded else (0.026 if sprint else 0.02)
        player.vel[0] += (push[0] * np.cos(a) - push[1] * np.sin(a)) * power
        player.vel[2] += (push[1] * np.cos(a) + push[0] * np.sin(a)) * power
        hit_wall = self._move()
        player.vel[1] = (player.vel[1] - GRAVITY) * DRAG
        player.vel[[0, 2]] *= SLIP if grounded else 0.91

        look = self._look()
        line = {"t": self.time, "p": [round(float(v), 3) for v in player.pos],
                "v": [round(float(v), 4) for v in player.vel], "r": [round(player.yaw, 3), round(player.pitch, 3)],
                "og": player.on_ground, "slot": player.slot, "km": sorted(keys), "ev": events}  # fmt: skip
        line |= {name: True for name, on in (("spr", sprint), ("snk", sneak), ("hc", hit_wall)) if on}
        if look:
            line["look"] = look
        mining = "attack" in keys and player.slot != self.warp_slot  # the teleport item digs nothing
        target = tuple(look["b"]) if look and mining and look["id"] in self.breakable else None
        if target != self.digging:
            if self.digging is not None:
                events.append({"k": "brk", "e": 0, "b": list(self.digging), "s": 10})
            self.digging, self.hits = target, 0
        if target is not None:
            self.hits += 1
            line["dig"] = {"b": list(target), "p": 0.0}
            if self.hits >= self.break_ticks:
                self.world.set_block(*target, GONE)
                events.append({"k": "blk", "b": list(target), "id": GONE})
                events.append({"k": "brk", "e": 0, "b": list(target), "s": 10})
                self.digging, self.hits, self.broken = None, 0, self.broken + 1
            else:
                events.append({"k": "brk", "e": 0, "b": list(target), "s": self.hits * 10 // self.break_ticks})
        self.time += 1
        return line


@dataclass(frozen=True)
class Start:
    """A moment to take over from: just before the player went on to mine a block of one of `kinds`."""

    session: Path
    tick: int
    kinds: tuple[str, ...]
    human_broken: int  # what the player mined in the ticks that follow
    destination: tuple[float, float, float] | None = None  # travel only: get here, mine nothing
    human_ticks: int = 0  # travel only: how long the player took to come within reach of it
    route: tuple[tuple[float, float, float], ...] = ()  # travel only: where the player went, as a guide would draw it
    break_ticks: int = 15  # how long the player's own blocks took here: it depends on the block and on their gear
    tool: int = -1  # the hotbar slot the player mined with


def family(kind: str) -> tuple[str, ...]:
    """The blocks that count as the same thing to mine: a gemstone is any of its colours and shapes."""
    return next((names for names in ALIASES.values() if kind in names), (kind,))


def find_starts(session: Path, ticks: int, every: int = 4, travel: float = 0.0, held_out: bool = True) -> list[Start]:
    """Take-over moments in the minutes training never saw, at most one per `ticks`: a hundred ticks before
    a block went. With `travel`, just after one went while the next was at least that many blocks away;
    those are for getting there, with nothing to mine on the way."""
    kept = slim(read_ticks(session))
    breaks = find_breaks(kept)
    at = np.array([found.tick for found in breaks])
    took = np.array([_dug(kept, found) for found in breaks])
    out: list[Start] = []
    for index, found in enumerate(breaks):
        tick = found.tick - 100
        unseen = (tick // MINUTE) % VAL_EVERY == VAL_EVERY - 1
        ahead = (at > tick) & (at <= tick + ticks)
        start = Start(session, tick, family(found.kind), int(ahead.sum()), break_ticks=int(np.median(took[ahead])),
                      tool=found.slot)  # fmt: skip
        if travel:
            tick = breaks[index - 1].tick + 5 if index else 0
            unseen = (tick // MINUTE) % VAL_EVERY == VAL_EVERY - 1
            centre = np.array(found.pos) + 0.5
            away = [np.linalg.norm(centre - t["p"]) if "p" in t else np.inf for t in kept[tick : found.tick]]
            near = next((i for i, d in enumerate(away) if d <= REACH), None)
            if not away or not travel <= away[0] <= TRAVEL_MAX or near is None or near > ticks:
                continue
            route = tuple(tuple(t["p"]) for t in kept[tick : tick + near : 5] if "p" in t)
            start = Start(session, tick, (), 0, tuple(centre.tolist()), near, route)
        if unseen == held_out and tick > 600 and (not out or tick - out[-1].tick > ticks):
            out.append(start)
    return out[::every]


def _dug(ticks: list[dict], found) -> int:
    """Ticks in a row the block was being dug before it went."""
    index = found.tick - 1
    while index >= 0 and (dig := ticks[index].get("dig")) and tuple(dig["b"]) == found.pos:
        index -= 1
    return max(found.tick - 1 - index, 1)


def rollouts(policy: Policy, vocab: dict, starts: list[Start], ticks: int, decode: Decode | None = None,
             seed: int = 0, speed: float = 0.36, break_ticks: int = 0, watch=None, warp: bool = True):  # fmt: skip
    """For each start (all of one session): the policy plays the sim for `ticks`. Yields what happened.

    `watch(start, line, action, live)` is called after every simulated tick."""
    if not starts:
        return
    session = starts[0].session
    base = Extractor(float(load_meta(session).get("sampling", {}).get("entityRadius", 24.0)))
    waiting = sorted(starts, key=lambda start: start.tick)
    running: list[tuple[Start, Live]] = []
    for index, tick in enumerate(read_ticks(session)):
        base.apply(tick)
        for _, live in running:
            live.step(tick)  # the last real ticks before the take-over, so its memory is not empty
        if waiting and index == waiting[0].tick - LEAD:
            start = waiting.pop(0)
            live = Live(policy, vocab, start.kinds, base.entity_range, decode or Decode(), seed)
            live.extractor = copy.deepcopy(base)
            live.sequencer.tool = start.tool if start.tool >= 0 else None
            running.append((start, live))
        if running and index == running[0][0].tick and "p" in tick:
            start, live = running.pop(0)
            yield _play(live, tick, start, ticks, speed, break_ticks, watch, warp)
        elif running and index == running[0][0].tick:
            running.pop(0)
        if not waiting and not running:
            return


def _play(live: Live, tick: dict, start: Start, ticks: int, speed: float, break_ticks: int, watch,
          warp: bool = True) -> dict:  # fmt: skip
    live.ticks = max(live.ticks, WARM_UP)
    world = live.extractor.world  # shared: the sim changes it and tells the policy through "blk" events too
    player = Player(np.array(tick["p"], dtype=np.float64), *tick["r"], slot=tick.get("slot", 0))
    warp_slot, reach = teleporter(live.extractor)
    sim = Sim(world, player, start.kinds, speed, break_ticks or start.break_ticks, warp_slot, reach or WARP_RANGE)
    action = {"keys": [], "yaw": 0.0, "pitch": 0.0}
    trace = {"pos": [], "yaw": [], "pitch": [], "command": [], "keys": [], "on_goal": [], "wall": []}
    route = [np.array(point) for point in start.route] + ([np.array(start.destination)] if start.destination else [])
    passed = 0  # points of the route already come near
    first = arrived = None  # the tick the first block went on; the tick the destination came within reach
    for now in range(ticks):
        line = sim.tick(action)
        if not warp:
            live.vocab = live.vocab | {"commands": 2}  # play as if it had never been taught to teleport
            live.sequencer.can_warp, live.sequencer.warp = False, None
        while passed < len(route) - 1 and np.linalg.norm(route[passed] - player.pos) < AHEAD:
            passed += 1
        live.sequencer.destination = route[passed] if route else None
        action = live.step(line)
        first = now if first is None and sim.broken else first
        if arrived is None and start.destination and np.linalg.norm(player.pos - start.destination) <= REACH:
            arrived = now
        if watch:
            watch(start, line, action, live)
        goal = action.get("goal")
        block = live.sequencer.block
        trace["pos"].append(line["p"])
        trace["yaw"].append(action["yaw"])
        trace["pitch"].append(action["pitch"])
        trace["command"].append(goal[0] if goal else 0)
        trace["keys"].append(action["keys"])
        trace["on_goal"].append(bool(block and line.get("look", {}).get("b") == list(block)))
        trace["wall"].append("hc" in line)
    out = summarise(trace) | {"warped": sim.warped, "session": start.session.name, "start": start.tick}
    if start.destination:
        left = float(np.linalg.norm(player.pos - start.destination))
        return out | {"arrived": ticks if arrived is None else arrived, "there": arrived is not None,
                      "left": round(left, 1), "human_ticks": start.human_ticks}  # fmt: skip
    return out | {"first": ticks if first is None else first, "broken": sim.broken,
                  "human_broken": start.human_broken}  # fmt: skip


def summarise(trace: dict) -> dict:
    pos, yaw, command = np.array(trace["pos"]), np.array(trace["yaw"]), np.array(trace["command"])
    steps = np.linalg.norm(np.diff(pos[:, [0, 2]], axis=0), axis=1)
    pressed = {key: sum(key in keys for keys in trace["keys"]) for key in ("fwd", "jump", "attack", "sneak", "sprint")}
    return {
        "ticks": len(command), "go": int((command == 1).sum()), "break": int((command == 2).sum()),
        "warp": int((command == 3).sum()),
        "idle": int((command == 0).sum()), "walked": round(float(steps[steps < 3].sum()), 1),
        "wall": int(np.sum(trace["wall"])), "on_goal": int(np.sum(trace["on_goal"])),
        "turn": round(float(np.abs(yaw).mean()), 2),  # degrees a tick
        "jitter": round(float(np.abs(np.diff(yaw)).mean()), 2),  # how much the turn changes tick to tick
        "flips": round(float((np.sign(yaw[1:]) * np.sign(yaw[:-1]) < 0).mean()), 3),  # share of ticks reversing
        **pressed,
    }  # fmt: skip


def mean(results: list[dict]) -> dict:
    """The average of every number over the rollouts, and how many there were."""
    keys = [key for key, value in (results[0] if results else {}).items() if isinstance(value, int | float)]
    return {"rollouts": len(results)} | {
        key: round(float(np.mean([r[key] for r in results])), 2) for key in keys if key != "start"
    }
