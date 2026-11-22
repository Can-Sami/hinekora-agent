"""The policy playing: the recorder's tick lines come in over a local socket, the next input goes back.

The mod sends exactly what it writes to a recording, so the features here are the ones the policy
was trained on, computed by the same code. What hindsight gave in training is decided here by a
sequencer: pick a block of a wanted kind, plan a way to a place it can be reached from, give GO
with a point a few blocks along that way, and BREAK once the block is within reach and in view.
"""

import json
import math
import socket
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import geometry as geo
from .actions import KEYS, PITCH_MAX, YAW_MAX, bin_centres
from .dataset import BLOCK_KEYS, MOTION, _lookup
from .features import NEIGHBOURS, OBSERVATION, SHAPES, Extractor, _in_sight
from .labels import BREAK, CARROT, FAR, GO, REACH, WARP, WARP_ITEM, WARP_JUMP, Goal
from .model import Config, Policy
from .plan import Ground, carrot
from .world import World

PORT = 25599
WARM_UP = 20  # ticks before the first input: the chunks around the player arrive over the first few
CANDIDATES = 12  # nearest wanted blocks tried, in order, until one can be walked to
SIGHT = 24  # blocks each way the sequencer looks and plans in
PATIENCE = 200  # ticks on one block, walking or mining, before trying another
ASTRAY = 60  # ticks of BREAK without the crosshair on the block before trying another
REPLAN = 40  # ticks between plans for the same block: other players change the world too
RETRY = 10  # ticks between looks around while there is nothing to mine
WARP_MIN = 14  # steps of the way left before a teleport is worth taking the item out for
WARP_NEAR, WARP_FAR = 6.0, 10.0  # blocks from the eye a teleport is aimed at; the item carries about ten
WARP_PATIENCE = 40  # ticks to get one done
WARP_REST = 100  # ticks without one after one that did not happen
NEAR = 6  # blocks each way that matter for whether a block in reach is in view
SLOW = 0.05  # seconds a reply may take before it is logged; the game gives up after 0.1
COLOURS = ("white", "orange", "magenta", "light_blue", "yellow", "lime", "pink", "gray", "light_gray", "cyan",
           "purple", "blue", "brown", "green", "red", "black")  # fmt: skip
ALIASES = {
    "gemstone": tuple(f"minecraft:{c}_stained_glass{pane}" for c in COLOURS for pane in ("", "_pane")),
    "tungsten": ("minecraft:infested_cobblestone", "minecraft:clay"),
    "umber": ("minecraft:terracotta", "minecraft:brown_terracotta", "minecraft:smooth_red_sandstone"),
    "glacite": ("minecraft:packed_ice",),
}
IDLE = {"keys": [], "yaw": 0.0, "pitch": 0.0}
_KINDS = {"f": torch.float32, "u": torch.int64, "b": torch.bool}


def block_names(kinds: list[str]) -> tuple[str, ...]:
    """"tungsten" -> its blocks; a block id stands for itself."""
    return tuple(name for kind in kinds for name in ALIASES.get(kind, (kind,)))


@dataclass(frozen=True)
class Decode:
    """How the policy's probabilities become one action. The defaults are what did best in the simulator."""

    # "mean" of the predicted bins: a steady turn towards where the policy wants to look. "sample" draws a
    # bin instead (jumpier than the recordings: each tick's draw knows nothing of the last), "flow" draws
    # with luck that changes slowly, "mode" takes the likeliest, "ensemble" averages what the last few
    # ticks each predicted for this one
    camera: str = "mean"
    temperature: float = 0.7  # "sample" only
    ensemble: int = 3
    hold: float = 0.8  # "flow" only: how much of the last tick's luck carries over, 0 is "sample"
    still: float = 0.2  # degrees: a "mean" or "ensemble" turn smaller than this is no turn at all
    # "sticky": a key that is up goes down by a draw from the sharpened probability, so a walk or a jump the
    # policy gives a small chance for several ticks does start; a key that is down stays down until the
    # policy gives it under one half. "sample" draws every tick, "threshold" presses at one half
    keys: str = "sticky"
    sharpen: float = 1.5  # p^a / (p^a + (1-p)^a) before the draw
    switch: float = 0.3  # the chance another hotbar slot needs to be taken


class Sequencer:
    """Turns "mine this kind" into the command for each tick."""

    def __init__(self, kinds: tuple[str, ...]) -> None:
        self.kinds = kinds
        self.block: tuple[int, int, int] | None = None
        self.kind = ""
        self.way: list[np.ndarray] = []
        self.progress = 0
        self.age = 0  # ticks on this block
        self.planned = REPLAN  # ticks since the last plan; the first tick makes one
        self.avoid: dict[tuple[int, int, int], int] = {}  # blocks given up on -> ticks left
        self.mined = 0
        self.breaking = False  # BREAK has been given for this block; it stays BREAK while in reach
        self.astray = 0  # ticks of BREAK in a row with the crosshair somewhere else
        self.destination: np.ndarray | None = None  # where to head when nothing to mine is in sight
        self.can_warp = False  # the teleport item is on the hotbar
        self.warp: tuple[float, float, float] | None = None  # where the teleport under way should land
        self.warping = 0  # ticks on it
        self.rest = 0  # ticks until the next one may be tried
        self.warps = 0
        self.last: np.ndarray | None = None  # where the player was a tick ago
        self.far: tuple[float, float, float] | None = None

    def goal(self, world: World, tick: dict) -> Goal | None:
        """The command for this tick. `far` is then where the walk is heading: further down the way, or the goal."""
        self.far = None
        goal = self._goal(world, tick)
        if self.far is None and goal.command != BREAK:  # mining heads nowhere; a walk with no way heads for its goal
            self.far = goal.point
        return goal

    def _goal(self, world: World, tick: dict) -> Goal:
        pos = np.array(tick["p"], dtype=np.float64)
        eye = pos + (0.0, geo.EYE_SNEAKING if tick.get("snk") else geo.EYE, 0.0)
        centre = np.floor(pos).astype(int)
        self.avoid = {block: left - 1 for block, left in self.avoid.items() if left > 1}
        self._warped(pos)
        self.age += 1
        self.planned += 1
        if self.block is not None and world.names[world.block(*self.block)] != self.kind:
            self.mined += 1
            self.block, self.planned, self.breaking, self.astray = None, REPLAN, False, 0  # the next one, at once
        self._follow(world, tick)
        if self.block is not None and (self.age > PATIENCE or self.astray > ASTRAY):
            self.avoid[self.block] = 3 * PATIENCE
            self.block, self.planned, self.breaking, self.astray = None, REPLAN, False, 0
        if self.planned >= (REPLAN if self.block is not None else RETRY):
            view = geo.direction(np.array(tick["r"][0]), np.array(tick["r"][1]))
            self._choose(world, world.cube(*centre, SIGHT), world.open(), pos, eye, centre, view)
        if self.block is None and self.way:
            return self._along(world, pos, eye, centre)  # nothing to mine in sight: on towards where there is
        if self.block is None:
            return Goal(GO, tuple(pos.tolist()))  # and nowhere to go: stay put, as a player with no plan does
        middle = np.array(self.block) + 0.5
        if np.linalg.norm(middle - eye) <= REACH:
            near = world.cube(*centre, NEAR)
            if self.breaking or _in_sight(near, world.open(), eye, centre, self.block, NEAR):
                self.breaking = True
                return Goal(BREAK, tuple(middle.tolist()), self.block, self.kind)
        self.breaking = False
        if not self.way:
            return Goal(GO, tuple(middle.tolist()))  # no way known: head for it and let a new plan sort it out
        return self._along(world, pos, eye, centre)

    def _along(self, world: World, pos, eye, centre) -> Goal:
        """The next thing to do on the way: walk to a point of it, or teleport further down it."""
        near, air = world.cube(*centre, NEAR + 2), world.open()

        def straight(point: np.ndarray) -> bool:  # feet and head both have an open line to where they would be
            cell = [int(v) for v in np.floor(point)]
            return all(_in_sight(near, air, pos + (0.0, up + 0.5, 0.0), centre, (cell[0], cell[1] + up, cell[2]),
                                 NEAR + 2) for up in (0, 1))  # fmt: skip

        self.progress, point = carrot(self.way, pos, self.progress, CARROT, straight)
        self.far = tuple(carrot(self.way, pos, self.progress, FAR)[1].tolist())
        if self.warp is None and self.can_warp and not self.rest and len(self.way) - self.progress >= WARP_MIN:
            self.warp, self.warping = self._landing(world, eye, centre), 0
        if self.warp is not None:
            return Goal(WARP, self.warp)
        return Goal(GO, tuple(point.tolist()))

    def _warped(self, pos: np.ndarray) -> None:
        """Keeps track of a teleport under way: done once the player is suddenly elsewhere, dropped if it drags on."""
        jumped = self.last is not None and np.linalg.norm(pos - self.last) > WARP_JUMP
        self.last, self.rest = pos, max(self.rest - 1, 0)
        if jumped:
            self.warps += self.warp is not None
            self.warp, self.planned = None, REPLAN  # wherever that was, the way from here is a new one
        elif self.warp is not None:
            self.warping += 1
            if self.warping > WARP_PATIENCE or self.breaking:
                self.warp, self.rest = None, WARP_REST

    def _landing(self, world: World, eye, centre) -> tuple[float, float, float] | None:
        """The furthest place along the way that a teleport from here would reach in a straight, open line."""
        cube, air = world.cube(*centre, SIGHT), world.open()
        for point in self.way[:self.progress:-1]:
            if WARP_NEAR <= np.linalg.norm(point - eye) <= WARP_FAR:
                feet = tuple(int(v) for v in np.floor(point))
                head = (feet[0], feet[1] + 1, feet[2])
                if all(_in_sight(cube, air, eye, centre, cell, SIGHT) for cell in (feet, head)):
                    return tuple(point.tolist())
        return None

    def _follow(self, world: World, tick: dict) -> None:
        """If the policy is mining another wanted block, that one is the goal now: the plan follows the hands."""
        look, dig = tick.get("look") or {}, tick.get("dig")
        on_goal = self.block is not None and look.get("b") == list(self.block)
        self.astray = 0 if on_goal or not self.breaking else self.astray + 1
        if dig and not on_goal and tuple(dig["b"]) not in self.avoid:
            name = world.names[world.block(*dig["b"])]
            if name in self.kinds:
                self.block, self.kind, self.breaking = tuple(dig["b"]), name, True
                self.age = self.astray = self.planned = 0
                self.way = []

    def _choose(self, world: World, cube, air, pos, eye, centre, view) -> None:
        """The block to go for: of those that can be mined from here the one nearest the crosshair, as a
        player sweeping a vein takes them; else the nearest one there is a way to."""
        if self.breaking:
            self.planned = 0  # being mined: another one must not pull the aim away half way through
            return
        wanted = self._nearest(world, cube, air, eye, centre)
        off = [1.0 - (np.array(block) + 0.5 - eye) @ view / np.linalg.norm(np.array(block) + 0.5 - eye)
               for block in wanted]  # fmt: skip
        by_view = [wanted[i] for i in np.argsort(off)]
        found = next(((block, []) for block in by_view if self._minable(cube, air, eye, centre, block)), None)
        if found is None:
            ground = Ground(cube, air)
            start = self._feet(ground, pos, centre)
            ahead = wanted[:CANDIDATES]
            if self.block is not None:  # the one already being walked to comes first
                ahead = [self.block, *(block for block in ahead if block != self.block)]
            walks = ((block, self._way(ground, cube, air, start, block, centre)) for block in ahead)
            found = next(((block, way) for block, way in walks if way is not None), None)
            found = found or (None, self._toward(ground, start, centre))
        block, self.way = found
        if block != self.block:
            self.warp = None  # that teleport was on the way to the other one
        if block != self.block and block is not None:
            self.kind, self.age = world.names[world.block(*block)], 0
        self.block, self.progress, self.planned = block, 0, 0

    def _toward(self, ground: Ground, start, centre) -> list[np.ndarray]:
        """The way to the place nearest the destination that can be walked to from here; none without one, or there."""
        if self.destination is None or start is None:
            return []
        cells = ground.reached(start)
        where = cells[:, [2, 0, 1]] - SIGHT + centre + (0.5, 0.0, 0.5)
        best = cells[np.argmin(np.linalg.norm(where - self.destination, axis=1))]
        spot = np.zeros(ground.stand.shape, dtype=bool)
        spot[tuple(best)] = True
        way = ground.path(start, spot)
        return [np.array([x, y, z]) - SIGHT + centre + (0.5, 0.0, 0.5) for y, z, x in way] if len(way) > 1 else []

    @staticmethod
    def _minable(cube, air, eye, centre, block) -> bool:
        """In reach and in view from where the player stands."""
        near = np.linalg.norm(np.array(block) + 0.5 - eye) <= REACH - 0.5
        return bool(near) and _in_sight(cube, air, eye, centre, block, SIGHT)

    def _way(self, ground: Ground, cube, air, start, block, centre) -> list[np.ndarray] | None:
        """Feet positions from `start` to the nearest place the block can be mined from; None if there is none."""
        local = np.array(block)[[1, 2, 0]] - centre[[1, 2, 0]] + SIGHT  # (y, z, x) in the cube
        low, high = np.maximum(local - 5, 1), np.minimum(local + 6, len(cube) - 1)
        spots = np.zeros(cube.shape, dtype=bool)
        for y, z, x in np.argwhere(ground.stand[low[0] : high[0], low[1] : high[1], low[2] : high[2]]) + low:
            eye = np.array([x, y, z]) - SIGHT + centre + (0.5, geo.EYE, 0.5)
            if np.linalg.norm(np.array(block) + 0.5 - eye) <= REACH - 1.0:
                spots[y, z, x] = _in_sight(cube, air, eye, centre, block, SIGHT)
        if start is None or not spots.any():
            return None
        cells = ground.path(start, spots)
        if not cells:
            return None
        return [np.array([x, y, z]) - SIGHT + centre + (0.5, 0.0, 0.5) for y, z, x in cells]

    @staticmethod
    def _feet(ground: Ground, pos, centre) -> tuple[int, int, int] | None:
        """The cell the player stands in, or the one under them while they are in the air."""
        for down in range(4):
            cell = (SIGHT - down, SIGHT, SIGHT)
            if ground.stand[cell]:
                return cell
        return None

    def _nearest(self, world: World, cube, air, eye, centre) -> list[tuple[int, int, int]]:
        """Wanted blocks with an open side, nearest first; the cube's outer layer has no known neighbours."""
        ids = [world.id_of(name) for name in self.kinds]
        found = np.argwhere(np.isin(cube[1:-1, 1:-1, 1:-1], ids)) + 1  # (y, z, x) in the cube
        if not len(found):
            return []
        open_air = air[cube]
        exposed = np.zeros(len(found), dtype=bool)
        for dy, dz, dx in NEIGHBOURS:
            exposed |= open_air[found[:, 0] + dy, found[:, 1] + dz, found[:, 2] + dx]
        where = found[exposed][:, [2, 0, 1]] - SIGHT + centre  # (y, z, x) -> (x, y, z)
        order = np.argsort(np.linalg.norm(where + 0.5 - eye, axis=1))
        blocks = [tuple(int(v) for v in where[i]) for i in order]
        return [block for block in blocks if block not in self.avoid]


class Live:
    """One connection's worth of play: the world so far, the policy's memory, the current goal."""

    def __init__(self, policy: Policy, vocab: dict, kinds: tuple[str, ...], entity_range: float,
                 decode: Decode = Decode(), seed: int | None = None) -> None:  # fmt: skip  # noqa: B008
        self.policy, self.vocab, self.decode = policy, vocab, decode
        self.blind = bool(vocab.get("blind"))  # trained without its own motion: it must not see it here either
        self.extractor = Extractor(entity_range)
        self.sequencer = Sequencer(kinds)
        self.plans: list[dict[str, torch.Tensor]] = []  # expected turns per tick ahead, newest first
        self.down = torch.zeros(len(KEYS), dtype=torch.bool)
        self.memory: torch.Tensor | None = None
        self.luck: dict[str, float] = {}
        self.rng = torch.Generator()
        if seed is not None:
            self.rng.manual_seed(seed)
        self.ticks = 0
        self._blocks = self._items = np.zeros(0, dtype=np.int64)

    @torch.no_grad()
    def step(self, tick: dict) -> dict:
        """The input for the next tick: keys to hold, degrees to turn, the hotbar slot."""
        extractor = self.extractor
        extractor.apply(tick)
        self.ticks += 1
        if "p" not in tick or extractor.state.screen:
            return IDLE
        if self.vocab.get("commands", BREAK) >= WARP:  # an older policy has never been told to teleport
            self.sequencer.can_warp = extractor.items.get(WARP_ITEM, -1) in extractor.state.hotbar
        goal = self.sequencer.goal(extractor.world, tick)
        row = extractor.observe(tick, goal, self.sequencer.far if self.vocab.get("free") else None)
        self.seen = self._tensors(row)  # kept for whoever wants to learn from this tick
        logits, self.memory = self.policy(self.seen, self.memory)
        if self.ticks <= WARM_UP:
            return IDLE | {"slot": tick.get("slot", 0)}
        first = {name: values[0, 0, 0] for name, values in logits.items()}
        if self.decode.camera == "ensemble":
            plan = {name: torch.softmax(logits[name][0, 0], -1) @ torch.from_numpy(bin_centres(limit)).float()
                    for name, limit in (("yaw", YAW_MAX), ("pitch", PITCH_MAX))}  # fmt: skip
            self.plans = [plan, *self.plans][: self.decode.ensemble]
        return {
            "keys": self._keys(first["keys"]),
            "slot": self._slot(first["slot"], tick.get("slot", 0)),
            "yaw": self._turn("yaw", first["yaw"], YAW_MAX),
            "pitch": self._turn("pitch", first["pitch"], PITCH_MAX),
            "goal": [goal.command, *(round(v, 2) for v in goal.point)] if goal else None,
        }

    def _keys(self, logits: torch.Tensor) -> list[str]:
        if self.decode.keys == "threshold":
            return [key for key, logit in zip(KEYS, logits.tolist(), strict=True) if logit > 0]
        # sharpened so a key held with p=0.9 is not let go one tick in ten, while a jump the policy
        # gives p=0.3 for several ticks running still gets pressed on one of them
        chance = torch.sigmoid(logits * self.decode.sharpen)
        down = torch.rand(len(KEYS), generator=self.rng) < chance
        if self.decode.keys == "sticky":  # starting is a draw, as above; letting go is the policy's plain say
            down = torch.where(self.down, logits > 0, down)
        self.down = down
        return [key for key, is_down in zip(KEYS, down.tolist(), strict=True) if is_down]

    def _slot(self, logits: torch.Tensor, held: int) -> int:
        """The slot in hand unless another is likely enough. A switch is right on one tick of many that
        would do, so the policy never gives one better than even odds on the tick itself."""
        chance = torch.softmax(logits, -1)
        chance[held] = 0.0
        other = int(chance.argmax())
        return other if float(chance[other]) >= self.decode.switch else held

    def _steady(self, turn: float) -> float:
        return round(turn, 3) if abs(turn) >= self.decode.still else 0.0

    def _turn(self, name: str, logits: torch.Tensor, limit: float) -> float:
        centres = torch.from_numpy(bin_centres(limit)).float()
        if self.decode.camera == "ensemble":  # the plan made i ticks ago said this about now at index i
            said = [float(plan[name][age]) for age, plan in enumerate(self.plans)]
            return self._steady(sum(said) / len(said))
        if self.decode.camera == "mean":
            return self._steady(float(torch.softmax(logits, -1) @ centres))
        if self.decode.camera == "flow":
            # a draw, but the luck behind it changes slowly: where the policy is unsure which way or how far, the
            # turn keeps to one side for a few ticks, a flick, instead of shaking from tick to tick
            fresh = float(torch.randn(1, generator=self.rng))
            self.luck[name] = self.decode.hold * self.luck.get(name, fresh) + (1 - self.decode.hold**2) ** 0.5 * fresh
            share = 0.5 * (1.0 + math.erf(self.luck[name] / 2**0.5))
            reached = torch.cumsum(torch.softmax(logits / self.decode.temperature, -1), 0)
            index = min(int(torch.searchsorted(reached, share)), len(centres) - 1)
            return self._steady(float(centres[index]))
        if self.decode.camera == "mode" or self.decode.temperature <= 0:
            return round(float(centres[logits.argmax()]), 3)
        # a bin drawn from what the policy predicts: the mean of two ways to turn would be neither
        index = torch.multinomial(torch.softmax(logits / self.decode.temperature, -1), 1, generator=self.rng)
        return round(float(centres[index]), 3)

    def _tensors(self, row: dict) -> dict[str, torch.Tensor]:
        names, items = self.extractor.world.names, self.extractor.items
        if len(self._blocks) != len(names):
            self._blocks = _lookup(names, self.vocab["blocks"])
        if len(self._items) != len(items):
            self._items = _lookup(list(items), self.vocab["items"])
        out = {}
        for key in OBSERVATION:
            value = np.asarray(row[key], dtype=SHAPES[key][1])
            if key in BLOCK_KEYS:
                value = self._blocks[value]
            elif key == "hotbar":
                value = self._items[value]
            elif key == "self" and self.blind:
                value = value.copy()
                value[MOTION] = 0.0
            elif value.dtype in (np.uint8, np.uint16):
                value = value.astype(np.int64)
            out[key] = torch.as_tensor(np.array(value))[None, None]
        return out


def load_policy(checkpoint: Path) -> tuple[Policy, dict]:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    policy = Policy(Config(**saved["config"]))
    policy.load_state_dict(saved["model"])
    policy.eval()
    with torch.no_grad():  # the first pass is slow; the game should not be the one waiting for it
        policy({key: torch.zeros((1, 1, *shape), dtype=_KINDS[np.dtype(kind).kind])
                for key, (shape, kind) in SHAPES.items()})  # fmt: skip
    return policy, saved["vocab"]


def serve(checkpoint: Path, kinds: list[str], port: int = PORT, decode: Decode = Decode(),
          ready=None) -> None:  # fmt: skip  # noqa: B008
    """Answers one game at a time on 127.0.0.1; each connection starts from an empty world."""
    torch.set_num_threads(2)
    policy, vocab = load_policy(checkpoint)
    with socket.create_server(("127.0.0.1", port)) as server:
        print(f"policy {checkpoint}; waiting on 127.0.0.1:{port}", flush=True)
        if ready:
            ready()
        while True:
            connection, _ = server.accept()
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with connection, connection.makefile("rwb") as stream:
                _play(stream, policy, vocab, kinds, decode)


def _play(stream, policy: Policy, vocab: dict, kinds: list[str], decode: Decode) -> None:
    hello = json.loads(stream.readline() or "{}")
    wanted = block_names(hello.get("kinds") or kinds)  # the game's menu says what to mine; --kind is the fallback
    live = Live(policy, vocab, wanted, float(hello.get("entityRadius", 24.0)), decode)
    print(f"game connected: {hello}; going for {', '.join(wanted)[:200]}", flush=True)
    spent, slowest = 0.0, 0.0
    try:
        for line in stream:
            started = time.perf_counter()
            reply = live.step(json.loads(line))
            stream.write(json.dumps(reply).encode() + b"\n")
            stream.flush()
            took = time.perf_counter() - started
            spent, slowest = spent + took, max(slowest, took)
            if took > SLOW:
                print(f"tick {live.ticks} took {took * 1000:.0f} ms", flush=True)
            if live.ticks % 200 == 0:
                pace = f"{spent / 200 * 1000:.1f} ms a tick, slowest {slowest * 1000:.0f} ms"
                print(f"tick {live.ticks}  {pace}  mined {live.sequencer.mined}  goal {reply.get('goal')}  "
                      f"keys {reply['keys']}", flush=True)  # fmt: skip
                spent, slowest = 0.0, 0.0
    except (ConnectionError, json.JSONDecodeError) as error:
        print(f"connection lost: {error}", flush=True)
    print(f"game disconnected after {live.ticks} ticks", flush=True)
