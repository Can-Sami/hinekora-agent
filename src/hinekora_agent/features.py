"""One session -> arrays: what the player could know each tick, and what they did next.

Row i pairs the state after tick i with the input of tick i+1: the camera turn of a tick is
already inside that tick's rotation, so the state a decision was made from is the tick before.

Block and item ids here are local to the session (tables in names.json); dataset.py maps them
onto the shared vocabulary, so a session never has to be extracted again when that changes.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import geometry as geo
from .actions import KEYS
from .labels import (
    ATTACK,
    BREAK,
    GO,
    USE,
    WARP,
    Goal,
    find_breaks,
    find_far,
    find_fights,
    find_goals,
    find_uses,
    find_warps,
    slim,
)
from .session import load_meta, read_ticks
from .world import World, body

# 8: how far off the aim is from the part of the block that can be hit; 9: breaks the server was late with;
# 10: ATTACK and USE, the slot a command is done with, where to stand for it, what kind each entity is and
# which one is the goal; 11: the aim is at a part of the block with more of it showing around, checked finely;
# 12: a teleport is a WARP whatever the item (the Aspect of the End, not only of the Void)
VERSION = 12
RADIUS = 16  # the cube everything below is read from
GRID_Y = (-4, 7)  # rows from the feet block: 4 below to 6 above
GRID_HALF = 7
RAY_YAW = np.linspace(-50.0, 50.0, 11)
RAY_PITCH = np.linspace(-30.0, 30.0, 7)
RAY_STEPS = np.arange(0.25, RADIUS + 0.01, 0.25)
BOI_RADIUS = 8
AIM_REACH = 4.5  # blocks from the eye that the crosshair reaches
AIM_STEPS = np.linspace(0.0, 1.0, 37)  # of the way to a point: an eighth of a block apart at full reach
AIM_CHECKS = 12  # points looked at finely before giving up on finding one the crosshair reaches
AIM_SIDE = 7  # points along each side of a whole block that `world.body` spreads through it
AIM_SUPPORT = 12  # of a point and the 26 around it: this many in view and it is no sliver
BOI_MAX = 24
ENT_MAX = 16
HIT_REACH = 3.0  # blocks from the eye that a left-click reaches a mob
# how tall a mob stands, to aim at its middle; the recorder does not write the box, so this is a guess per type
TALL = {"wolf": 0.85, "spider": 0.9, "cave_spider": 0.5, "silverfish": 0.3, "endermite": 0.3, "enderman": 2.9,
        "bat": 0.9, "slime": 1.0, "magma_cube": 1.0, "chicken": 0.7, "pig": 0.9, "sheep": 1.3, "cow": 1.4,
        "iron_golem": 2.7, "wither": 3.5, "ghast": 4.0, "blaze": 1.8, "creeper": 1.7, "armor_stand": 1.975}  # fmt: skip

SELF_DIM, LOOK_DIM, GOAL_DIM, BOI_DIM, ENT_DIM, AIM_DIM = 22, 5, 9, 5, 9, 5
ENT_DIM_BEFORE = 8  # without "this one is the goal", as policies from before version 10 take them


def middle(entity: dict) -> np.ndarray:
    """Where to aim at an entity: half way up it. Its box (`bb`: width, height) if the recording has it."""
    tall = entity["bb"][1] if "bb" in entity else TALL.get(entity["t"], 1.8)
    return np.array(entity["p"], dtype=np.float64) + (0.0, tall / 2.0, 0.0)


def entity_kind(entity: dict) -> str:
    """What an entity is, to the policy: its type, with real players apart from the NPCs that share theirs."""
    if entity["t"] == "player":
        return "player" if entity.get("pl") else "npc"
    return entity["t"]


def _grid_index() -> list[tuple[np.ndarray, np.ndarray]]:
    """Per quadrant, the cube (z, x) indices of a [forward][right] sheet centred on the player."""
    steps = np.arange(-GRID_HALF, GRID_HALF + 1)
    forward, right = np.meshgrid(steps, steps, indexing="ij")
    out = []
    for q in range(4):
        x = RADIUS + right * geo.RIGHT[q][0] + forward * geo.FORWARD[q][0]
        z = RADIUS + right * geo.RIGHT[q][1] + forward * geo.FORWARD[q][1]
        out.append((z, x))
    return out


GRID_INDEX = _grid_index()
NEIGHBOURS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


def item_key(item: dict | None) -> str:
    return "" if not item else item.get("sb") or item.get("id") or ""


@dataclass
class _State:
    """What carries over from tick to tick."""

    episode: int = 0
    screen: bool = False
    hotbar: tuple[int, ...] = (0,) * 9
    hp: float = 1.0
    ents: tuple[dict, ...] = ()
    previous_ents: dict[int, list[float]] | None = None
    stages: dict[tuple[int, int, int], int] | None = None


class Extractor:
    def __init__(self, entity_range: float) -> None:
        self.world = World()
        self.items: dict[str, int] = {"": 0}
        self.kinds: dict[str, int] = {"": 0}  # entity kinds, see `entity_kind`
        self.entity_range = entity_range
        self.state = _State(previous_ents={}, stages={})
        self.rows: dict[str, list] = {}
        self.block_counts: dict[int, int] = {}

    def _item(self, item: dict | None) -> int:
        return self.items.setdefault(item_key(item), len(self.items))

    def apply(self, tick: dict) -> bool:
        """Applies the tick's events; True when the camera was moved by the server."""
        state, moved = self.state, False
        for event in tick.get("ev", ()):
            kind = event["k"]
            if kind == "chunk":
                self.world.put_chunk(event)
            elif kind == "blk":
                self.world.set_block(*event["b"], event["id"] + event.get("st", ""))
            elif kind == "ents":
                state.previous_ents = {e["e"]: e["p"] for e in state.ents}
                state.ents = tuple(event["v"])
            elif kind == "brk":
                pos = tuple(event["b"])
                if 0 <= event["s"] <= 9:
                    state.stages[pos] = event["s"]
                else:
                    state.stages.pop(pos, None)
            elif kind == "hotbar":
                state.hotbar = tuple(self._item(i) for i in event["v"])
            elif kind == "hp":
                state.hp = event["v"][0] / max(event["v"][1], 1.0)
            elif kind == "screen":
                state.screen = event["v"] is not None
            elif kind == "world":
                self.world.clear()
                state.stages.clear()
                state.ents, state.previous_ents = (), {}
                state.episode += 1
            elif kind == "gap":
                state.episode += 1
            elif kind == "tp":
                moved = True
        return moved

    def add(self, tick: dict, goal: Goal | None, free: Goal | None = None, far=None) -> None:
        """`free` is the goal as it is without a WARP command, `far` where that walk is heading."""
        moved = self.apply(tick)
        state = self.state
        row: dict[str, object] = {
            "episode": state.episode,
            "has_player": "p" in tick,
            "valid": "p" in tick and "auto" not in tick and not state.screen,
            "cam_valid": not moved,
            "keys": [k in tick.get("km", ()) for k in KEYS],
            "slot": tick.get("slot", 0),
            "rot": tick.get("r", (0.0, 0.0)),
        }
        if "p" in tick:
            row.update(self.observe(tick, goal, far))
            pos = np.array(tick["p"], dtype=np.float64)
            eye = pos + (0.0, geo.EYE_SNEAKING if tick.get("snk") else geo.EYE, 0.0)
            row["free_goal"] = self._goal(free, pos, eye, *tick["r"])[0]
            row["free_type"] = free.command if free else 0
        for key, value in row.items():
            self.rows.setdefault(key, []).append(value)

    def observe(self, tick: dict, goal: Goal | None, far=None) -> dict[str, object]:
        """What the player could know after this tick; `apply` must have seen the tick first. `far` is the
        place the walk is heading for beyond the goal, if the policy is one that is told."""
        state, world = self.state, self.world
        pos = np.array(tick["p"], dtype=np.float64)
        yaw, pitch = tick["r"]
        eye = pos + (0.0, geo.EYE_SNEAKING if tick.get("snk") else geo.EYE, 0.0)
        centre = np.floor(pos).astype(int)
        cube = world.cube(*centre, RADIUS)
        air = world.air()

        z_index, x_index = GRID_INDEX[geo.quadrant(yaw)]
        grid = cube[RADIUS + GRID_Y[0] : RADIUS + GRID_Y[1]][:, z_index, x_index]
        ids, counts = np.unique(grid, return_counts=True)
        for block, count in zip(ids.tolist(), counts.tolist(), strict=True):
            self.block_counts[block] = self.block_counts.get(block, 0) + count

        turn = np.radians(geo.residual(yaw))
        slot = np.zeros(9, dtype=np.float32)
        slot[tick.get("slot", 0)] = 1.0
        flags = [tick.get(k, False) for k in ("og", "spr", "snk", "hc", "wet")] + [tick.get("hurt", 0) > 0]
        velocity = geo.to_ego(np.array(tick.get("v", (0, 0, 0)), dtype=np.float64), yaw) * 4.0
        own = np.concatenate([velocity, [pitch / 90.0, np.sin(turn), np.cos(turn)], flags, [state.hp], slot])

        ray_dist, ray_kind = _rays(cube, air, eye, centre, yaw, pitch)
        if goal is not None and goal.entity is not None:  # a mob moves: where it is now is where the goal is
            body_at = self._body(goal.entity)
            # gone, or out of what the recorder writes: nothing to aim at, so stay as a player with no plan does
            mob = (goal.command, goal.slot, goal.entity, goal.stand)
            goal = Goal(GO, tuple(pos.tolist())) if body_at is None else Goal(
                mob[0], tuple(body_at.tolist()), slot=mob[1], entity=mob[2], stand=mob[3])  # fmt: skip
        goal_row, goal_kind = self._goal(goal, pos, eye, yaw, pitch)
        stand = Goal(GO, goal.stand) if goal is not None and goal.stand is not None else None
        boi, boi_mask = _blocks_of_interest(cube, air, goal_kind, eye, centre, yaw)
        ents, ent_mask, ent_kind = self._entities(eye, yaw, goal.entity if goal else None)
        look, look_kind = self._look(tick, goal)
        looked = tick.get("look") or {}
        if goal is not None and goal.entity is not None:
            aim = self._aim_entity(goal, cube, eye, centre, yaw, pitch, looked.get("e"))
        else:
            aim = self._aim(goal, cube, eye, centre, yaw, pitch, looked.get("b"))
        return {
            "self": own.astype(np.float32), "hotbar": state.hotbar, "grid": grid,
            "ray_dist": ray_dist, "ray_kind": ray_kind, "goal": goal_row, "goal_kind": goal_kind,
            "goal_type": goal.command if goal else 0, "boi": boi, "boi_mask": boi_mask,
            "goal_slot": goal.slot + 1 if goal else 0, "goal_target": goal.target if goal else 0,
            "stand": self._goal(stand, pos, eye, yaw, pitch)[0],
            "far": self._goal(Goal(GO, tuple(far)) if far is not None else None, pos, eye, yaw, pitch)[0],
            "ents": ents, "ent_mask": ent_mask, "ent_kind": ent_kind, "look": look, "look_kind": look_kind,
            "aim": aim,
        }  # fmt: skip

    def _body(self, entity: int) -> np.ndarray | None:
        """The middle of an entity that is among those the recorder wrote this tick."""
        return next((middle(found) for found in self.state.ents if found["e"] == entity), None)

    def _goal(self, goal: Goal | None, pos, eye, yaw: float, pitch: float) -> tuple[np.ndarray, int]:
        """Where the goal is from the player: from the eye to a block, a mob or where a teleport lands, from
        the feet to a place to walk to. A right-click at nothing has no place: only that there is a goal."""
        row = np.zeros(GOAL_DIM, dtype=np.float32)
        if goal is None:
            return row, 0
        if goal.command == USE and goal.block is None and goal.entity is None:
            row[0] = 1.0
            return row, 0
        ego = geo.to_ego(np.array(goal.point) - (pos if goal.command == GO else eye), yaw)
        distance = float(np.linalg.norm(ego))
        bearing = np.arctan2(ego[0], ego[2])
        rise = -np.degrees(np.arctan2(ego[1], np.hypot(ego[0], ego[2])))
        row[:] = [1.0, 1.0, *np.clip(ego / 16.0, -2.0, 2.0), np.log1p(distance) / 4.0,
                  np.sin(bearing), np.cos(bearing), (rise - pitch) / 90.0]  # fmt: skip
        return row, self.world.id_of(goal.kind) if goal.kind else 0

    def _aim(self, goal: Goal | None, cube, eye, centre, yaw: float, pitch: float, looked=None) -> np.ndarray:
        """The turn and tilt, in degrees, that would put the crosshair on the nearest part of the block to
        mine that can be hit from here: of its real shape (a pane seen edge-on is a thin strip), within
        reach, with nothing in front. A block half behind another is mined by its other half, and the goal
        only says where the middle of the cell is. Twice, coarse and fine, then whether any part can be hit;
        if none can, the nearest part whatever is in front. With the crosshair on the block there is no turn to make."""
        row = np.zeros(AIM_DIM, dtype=np.float32)
        if goal is None or goal.block is None:
            return row
        if looked is not None and tuple(looked) == goal.block:
            row[4] = 1.0
            return row
        delta = body(self.world.pane(*goal.block)) + goal.block - eye
        turn = (-np.degrees(np.arctan2(delta[:, 0], delta[:, 2])) - yaw + 180.0) % 360.0 - 180.0
        tilt = -np.degrees(np.arctan2(delta[:, 1], np.hypot(delta[:, 0], delta[:, 2]))) - pitch
        off = (turn * np.cos(np.radians(pitch))) ** 2 + tilt**2
        # along the line to each point, a step every eighth of a block: is any cell but the block's own in the way
        cells = np.floor(eye + delta[:, None, :] * AIM_STEPS[None, :, None]).astype(int)
        own = (cells == np.array(goal.block)).all(-1)
        at = np.clip(cells - centre + RADIUS, 0, 2 * RADIUS)
        clear = (self.world.open()[cube[at[..., 1], at[..., 2], at[..., 0]]] | own).all(1)
        seen = clear & (np.linalg.norm(delta, axis=1) <= AIM_REACH)
        # a part that shows with the parts around it showing too, if there is one: a sliver between two other
        # blocks is the nearest thing to the crosshair as often as not, and no hand holds on it while walking
        wide = seen & (_support(seen) >= AIM_SUPPORT) if len(seen) == AIM_SIDE**3 else seen
        wide = wide if wide.any() else seen
        nearest = np.argmin(np.where(wide, off, np.inf) if wide.any() else off)
        # an eighth of a block a step lets a line through that clips the corner of the block beside: the point
        # to aim at is looked at again, finely, and the next nearest taken if the crosshair would not reach it
        for _ in range(AIM_CHECKS if wide.any() else 0):
            if self._reached(eye, delta[nearest], goal.block, cube, centre):
                break
            seen[nearest] = wide[nearest] = False
            wide = wide if wide.any() else seen
            if not wide.any():
                nearest = np.argmin(off)
                break
            nearest = np.argmin(np.where(wide, off, np.inf))
        both = np.array([turn[nearest], tilt[nearest]])
        row[:] = [*np.clip(np.concatenate([both / 45.0, both / 5.0]), -2.0, 2.0), seen.any()]
        return row

    def _reached(self, eye, delta, block, cube, centre) -> bool:
        """Whether a line from the eye along `delta` gets to `block` with nothing in front: a step every fiftieth
        of a block, as fine as the game's own crosshair needs."""
        length = float(np.linalg.norm(delta))
        steps = np.arange(0.0, length, 0.02) / max(length, 1e-6)
        cells = np.floor(eye + delta * steps[:, None]).astype(int)
        cells = cells[(cells != np.array(block)).any(1)]
        at = np.clip(cells - centre + RADIUS, 0, 2 * RADIUS)
        return bool(self.world.open()[cube[at[:, 1], at[:, 2], at[:, 0]]].all())

    def _aim_entity(self, goal: Goal, cube, eye, centre, yaw: float, pitch: float, looked=None) -> np.ndarray:
        """The same for a mob: the turn and tilt to its middle, and whether a click from here would reach it
        (near enough, nothing solid between). With the crosshair on it there is no turn to make."""
        row = np.zeros(AIM_DIM, dtype=np.float32)
        delta = np.array(goal.point) - eye
        distance = float(np.linalg.norm(delta))
        steps = np.arange(0.2, distance, 0.2)
        cell = np.floor(eye + delta / max(distance, 1e-6) * steps[:, None]).astype(int) - centre + RADIUS
        cell = cell[((cell >= 0) & (cell <= 2 * RADIUS)).all(1)]
        clear = bool(self.world.open()[cube[cell[:, 1], cell[:, 2], cell[:, 0]]].all())
        row[4] = float(clear and distance <= HIT_REACH)
        if looked is not None and looked == goal.entity:
            return row
        turn = (-np.degrees(np.arctan2(delta[0], delta[2])) - yaw + 180.0) % 360.0 - 180.0
        tilt = -np.degrees(np.arctan2(delta[1], np.hypot(delta[0], delta[2]))) - pitch
        both = np.array([turn, tilt])
        row[:4] = np.clip(np.concatenate([both / 45.0, both / 5.0]), -2.0, 2.0)
        return row

    def _look(self, tick: dict, goal: Goal | None) -> tuple[np.ndarray, int]:
        look = tick.get("look")
        row = np.zeros(LOOK_DIM, dtype=np.float32)
        if not look:
            return row, 0
        if "b" not in look:
            row[1] = 1.0
            row[3] = bool(goal and goal.entity is not None and goal.entity == look.get("e"))
            return row, 0
        pos = tuple(look["b"])
        stage = self.state.stages.get(pos, -1)
        row[:] = [1.0, 0.0, min(look.get("d", 0.0), 8.0) / 5.0, bool(goal and goal.block == pos), (stage + 1) / 10.0]
        return row, self.world.id_of(look["id"])

    def _entities(self, eye: np.ndarray, yaw: float, goal: int | None = None) -> tuple[np.ndarray, ...]:
        """The nearest entities, what kind each is, and which one the command is about. That one is always
        among them, first, however many are nearer."""
        out = np.zeros((ENT_MAX, ENT_DIM), dtype=np.float32)
        mask = np.zeros(ENT_MAX, dtype=bool)
        kinds = np.zeros(ENT_MAX, dtype=np.uint16)
        seen = 0
        nearest = self.state.ents  # nearest first
        if goal is not None:
            nearest = sorted(nearest, key=lambda entity: entity["e"] != goal)  # stable: the rest keep their order
        for entity in nearest:
            if seen == ENT_MAX:
                break
            is_goal = entity["e"] == goal
            if entity["t"] == "armor_stand" and not is_goal:
                continue  # name tags and holograms: the mob or player itself is its own entry
            where = np.array(entity["p"])
            before = self.state.previous_ents.get(entity["e"], entity["p"])
            ego = geo.to_ego(where - eye, yaw)
            distance = float(np.linalg.norm(ego))
            if distance > self.entity_range and not is_goal:
                continue
            speed = geo.to_ego(where - np.array(before), yaw) * 4.0
            out[seen] = [*ego / 16.0, *np.clip(speed, -4, 4), bool(entity.get("pl")), distance / 16.0, is_goal]
            kinds[seen] = self.kinds.setdefault(entity_kind(entity), len(self.kinds))
            mask[seen] = True
            seen += 1
        return out, mask, kinds


def _support(seen: np.ndarray) -> np.ndarray:
    """Per point of a whole block's `body`, how many of it and the 26 around it can be seen."""
    side = AIM_SIDE
    padded = np.pad(seen.reshape(side, side, side).astype(np.int8), 1)
    total = np.zeros((side, side, side), dtype=np.int8)
    for dx in range(3):
        for dy in range(3):
            for dz in range(3):
                total += padded[dx : dx + side, dy : dy + side, dz : dz + side]
    return total.ravel()


def _rays(cube, air, eye, centre, yaw, pitch) -> tuple[np.ndarray, np.ndarray]:
    """A fan of sight lines around the view direction: how far each gets, and what stops it."""
    yaws, pitches = np.meshgrid(yaw + RAY_YAW, np.clip(pitch + RAY_PITCH, -89.9, 89.9))
    heading = geo.direction(yaws.ravel(), pitches.ravel())
    points = eye + heading[:, None, :] * RAY_STEPS[None, :, None]
    cell = np.floor(points).astype(int) - centre + RADIUS
    inside = ((cell >= 0) & (cell <= 2 * RADIUS)).all(-1)
    cell = np.clip(cell, 0, 2 * RADIUS)
    block = cube[cell[..., 1], cell[..., 2], cell[..., 0]]
    solid = ~air[block] & inside
    first = solid.argmax(1)
    hit = solid.any(1)
    distance = np.where(hit, RAY_STEPS[first], RADIUS) / RADIUS
    kind = np.where(hit, block[np.arange(len(first)), first], 0)
    return distance.astype(np.float32), kind.astype(np.uint16)


def _in_sight(cube, air, eye, centre, target: tuple[int, int, int], radius: int = RADIUS, at=None) -> bool:
    """Nothing solid between the eye and the block (its own cells aside): its middle, or the point `at` of
    it. `cube` reaches `radius` each way."""
    offset = np.array(target) - centre
    if np.abs(offset).max() > radius:
        return False
    line = (np.array(target) + 0.5 if at is None else at) - eye
    length = float(np.linalg.norm(line))
    steps = np.arange(0.2, length, 0.2)
    cell = np.floor(eye + line / max(length, 1e-6) * steps[:, None]).astype(int)
    cell = cell[(cell != np.array(target)).any(1)] - centre + radius
    cell = cell[((cell >= 0) & (cell <= 2 * radius)).all(1)]
    return bool(air[cube[cell[:, 1], cell[:, 2], cell[:, 0]]].all())


def _blocks_of_interest(cube, air, kind: int, eye, centre, yaw) -> tuple[np.ndarray, np.ndarray]:
    """The nearest blocks of the goal's kind, so a goal without a position can still be chosen."""
    out = np.zeros((BOI_MAX, BOI_DIM), dtype=np.float32)
    mask = np.zeros(BOI_MAX, dtype=bool)
    if kind == 0:
        return out, mask
    low, high = RADIUS - BOI_RADIUS, RADIUS + BOI_RADIUS + 1
    found = np.argwhere(cube[low:high, low:high, low:high] == kind) + low  # (y, z, x) in the cube
    if not len(found):
        return out, mask
    open_air = air[cube]
    exposed = np.zeros(len(found), dtype=bool)
    for dy, dz, dx in NEIGHBOURS:
        exposed |= open_air[found[:, 0] + dy, found[:, 1] + dz, found[:, 2] + dx]
    world = found[:, [2, 0, 1]] - RADIUS + centre + 0.5  # (y, z, x) -> (x, y, z)
    ego = geo.to_ego(world - eye, yaw)
    distance = np.linalg.norm(ego, axis=1)
    nearest = np.argsort(distance)[:BOI_MAX]
    count = len(nearest)
    out[:count, :3] = ego[nearest] / BOI_RADIUS
    out[:count, 3] = distance[nearest] / BOI_RADIUS
    out[:count, 4] = exposed[nearest]
    mask[:count] = True
    return out, mask


SHAPES = {
    "self": ((SELF_DIM,), np.float32), "hotbar": ((9,), np.uint16),
    "grid": ((GRID_Y[1] - GRID_Y[0], 2 * GRID_HALF + 1, 2 * GRID_HALF + 1), np.uint16),
    "ray_dist": ((len(RAY_YAW) * len(RAY_PITCH),), np.float32),
    "ray_kind": ((len(RAY_YAW) * len(RAY_PITCH),), np.uint16),
    "goal": ((GOAL_DIM,), np.float32), "goal_kind": ((), np.uint16), "goal_type": ((), np.uint8),
    "goal_slot": ((), np.uint8), "goal_target": ((), np.uint8), "stand": ((GOAL_DIM,), np.float32),
    "far": ((GOAL_DIM,), np.float32),
    "boi": ((BOI_MAX, BOI_DIM), np.float32), "boi_mask": ((BOI_MAX,), bool),
    "ents": ((ENT_MAX, ENT_DIM), np.float32), "ent_mask": ((ENT_MAX,), bool), "ent_kind": ((ENT_MAX,), np.uint16),
    "look": ((LOOK_DIM,), np.float32), "look_kind": ((), np.uint16),
    "aim": ((AIM_DIM,), np.float32),
}  # fmt: skip
OBSERVATION = tuple(SHAPES)
# worked out from the above as a batch is made (dataset.mark_goal), not stored: which cells and sight lines hold
# a block of the goal's kind
DERIVED = {"grid_goal": (SHAPES["grid"][0], bool), "ray_goal": (SHAPES["ray_kind"][0], bool)}
INPUTS = (*OBSERVATION, *DERIVED)
# the same ticks labelled without WARP: a run trained with `free` swaps these in for goal and goal_type
FREE = {"free_goal": ((GOAL_DIM,), np.float32), "free_type": ((), np.uint8)}


def extract(session: Path, out: Path) -> dict:
    """Writes features.npz and names.json for one session into `out`; returns a short summary."""
    meta = load_meta(session)
    kept = slim(read_ticks(session))
    breaks = find_breaks(kept)
    warps = find_warps(kept)
    fights = find_fights(kept)
    uses = find_uses(kept, warps)
    goals = find_goals(kept, breaks, warps, fights, uses)
    free = find_goals(kept, breaks)
    far = find_far(kept, free)
    del kept
    extractor = Extractor(float(meta.get("sampling", {}).get("entityRadius", 24.0)))
    for index, tick in enumerate(read_ticks(session)):
        known = index < len(goals)
        extractor.add(tick, *((goals[index], free[index], far[index]) if known else (None, None, None)))
    arrays = _align(extractor.rows)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "features.npz", **arrays)
    names = {
        "version": VERSION, "session": session.name,
        "blocks": extractor.world.names, "items": list(extractor.items), "ents": list(extractor.kinds),
        "block_counts": {str(k): v for k, v in sorted(extractor.block_counts.items())},
    }  # fmt: skip
    (out / "names.json").write_text(json.dumps(names))
    command = arrays["goal_type"][arrays["valid"]]
    return {"session": session.name, "rows": int(len(arrays["valid"])), "usable": int(arrays["valid"].sum()),
            "breaks": len(breaks), "breaking": int((command == BREAK).sum()),
            "warps": len(warps), "warping": int((command == WARP).sum()),
            "fights": len(fights), "fighting": int((command == ATTACK).sum()),
            "uses": len(uses), "using": int((command == USE).sum())}  # fmt: skip


def _align(rows: dict[str, list]) -> dict[str, np.ndarray]:
    """State of tick i beside the input of tick i+1; ticks with no player get zeros and are not valid."""
    count = len(rows["valid"])
    valid = np.array(rows["valid"], dtype=bool)
    has_player = np.array(rows["has_player"], dtype=bool)
    episode = np.array(rows["episode"])
    rot = np.array(rows["rot"], dtype=np.float64)
    out: dict[str, np.ndarray] = {}
    for key, (shape, kind) in (SHAPES | FREE).items():
        full = np.zeros((count, *shape), dtype=kind)
        if rows.get(key):  # only ticks with a player have an entry
            full[has_player] = np.array(rows[key], dtype=kind)
        out[key] = full[:-1]
    out["valid"] = valid[:-1] & valid[1:] & (episode[:-1] == episode[1:])
    out["episode"] = episode[:-1].astype(np.int32)
    out["act_keys"] = np.array(rows["keys"], dtype=bool)[1:]
    out["act_slot"] = np.array(rows["slot"], dtype=np.uint8)[1:]
    out["act_yaw"] = (rot[1:, 0] - rot[:-1, 0]).astype(np.float32)
    out["act_pitch"] = (rot[1:, 1] - rot[:-1, 1]).astype(np.float32)
    out["cam_valid"] = np.array(rows["cam_valid"], dtype=bool)[1:]
    return out
