"""The policy playing: the recorder's tick lines come in over a local socket, the next input goes back.

The mod sends exactly what it writes to a recording, so the features here are the ones the policy
was trained on, computed by the same code. What hindsight gave in training (the block the player
went on to mine) is chosen here instead: the nearest block of a wanted kind, one in view first.
"""

import json
import socket
import time
from pathlib import Path

import numpy as np
import torch

from . import geometry as geo
from .actions import KEYS, PITCH_MAX, YAW_MAX, bin_centres
from .dataset import BLOCK_KEYS, _lookup
from .features import GOAL_HORIZON, NEIGHBOURS, OBSERVATION, RADIUS, SHAPES, Extractor, _in_sight
from .labels import Break
from .model import Config, Policy
from .world import World

PORT = 25599
WARM_UP = 20  # ticks before the first input: the chunks around the player arrive over the first few
CANDIDATES = 12  # nearest wanted blocks checked for being in view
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


class Picker:
    """Chooses the block to mine and stays with it until it is gone or has taken too long."""

    def __init__(self, kinds: tuple[str, ...]) -> None:
        self.kinds = kinds
        self.goal: Break | None = None
        self.seen = False
        self.age = 0
        self.picked = 0

    def pick(self, world: World, tick: dict) -> Break | None:
        self.age += 1
        goal = self.goal
        there = goal is not None and world.names[world.block(*goal.pos)] == goal.kind
        if there and self.seen and self.age <= GOAL_HORIZON:
            return goal
        pos = np.array(tick["p"], dtype=np.float64)
        eye = pos + (0.0, geo.EYE_SNEAKING if tick.get("snk") else geo.EYE, 0.0)
        centre = np.floor(pos).astype(int)
        cube, air = world.cube(*centre, RADIUS), world.air()
        found = self._nearest(world, cube, air, eye, centre)
        target = next((c for c in found if _in_sight(cube, air, eye, centre, c)), None)
        seen = target is not None
        target = target or (found[0] if found else None)
        if target is None:
            self.goal = None
        elif goal is None or goal.pos != target or self.age > GOAL_HORIZON:
            self.picked += 1
            self.goal, self.age = Break(self.picked, target, world.names[world.block(*target)]), 0
        self.seen = seen
        return self.goal

    def _nearest(self, world, cube, air, eye, centre) -> list[tuple[int, int, int]]:
        """Wanted blocks with an open side, nearest first; the cube's outer layer has no known neighbours."""
        ids = [world.id_of(name) for name in self.kinds]
        inner = cube[1:-1, 1:-1, 1:-1]
        found = np.argwhere(np.isin(inner, ids)) + 1  # (y, z, x) in the cube
        if not len(found):
            return []
        open_air = air[cube]
        exposed = np.zeros(len(found), dtype=bool)
        for dy, dz, dx in NEIGHBOURS:
            exposed |= open_air[found[:, 0] + dy, found[:, 1] + dz, found[:, 2] + dx]
        where = found[exposed][:, [2, 0, 1]] - RADIUS + centre  # (y, z, x) -> (x, y, z)
        order = np.argsort(np.linalg.norm(where + 0.5 - eye, axis=1))[:CANDIDATES]
        return [tuple(int(v) for v in where[i]) for i in order]


class Live:
    """One connection's worth of play: the world so far, the policy's memory, the current goal."""

    def __init__(self, policy: Policy, vocab: dict, kinds: tuple[str, ...], entity_range: float,
                 temperature: float = 0.7, seed: int | None = None) -> None:  # fmt: skip
        self.policy, self.vocab, self.temperature = policy, vocab, temperature
        self.extractor = Extractor(entity_range)
        self.picker = Picker(kinds)
        self.memory: torch.Tensor | None = None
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
        goal = self.picker.pick(extractor.world, tick)
        row = extractor.observe(tick, goal)
        logits, self.memory = self.policy(self._tensors(row), self.memory)
        if self.ticks <= WARM_UP:
            return IDLE | {"slot": tick.get("slot", 0)}
        first = {name: values[0, 0, 0] for name, values in logits.items()}
        return {
            "keys": [key for key, logit in zip(KEYS, first["keys"].tolist(), strict=True) if logit > 0],
            "slot": int(first["slot"].argmax()),
            "yaw": self._turn(first["yaw"], YAW_MAX),
            "pitch": self._turn(first["pitch"], PITCH_MAX),
            "goal": list(goal.pos) if goal else None,
        }

    def _turn(self, logits: torch.Tensor, limit: float) -> float:
        """A bin drawn from what the policy predicts; the mean of two ways to turn would be neither."""
        if self.temperature <= 0:
            index = int(logits.argmax())
        else:
            index = int(torch.multinomial(torch.softmax(logits / self.temperature, -1), 1, generator=self.rng))
        return round(float(bin_centres(limit)[index]), 3)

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


def serve(checkpoint: Path, kinds: list[str], port: int = PORT, temperature: float = 0.7,
          ready=None) -> None:  # fmt: skip
    """Answers one game at a time on 127.0.0.1; each connection starts from an empty world."""
    torch.set_num_threads(2)
    policy, vocab = load_policy(checkpoint)
    wanted = block_names(kinds)
    with socket.create_server(("127.0.0.1", port)) as server:
        print(f"policy {checkpoint} going for {', '.join(wanted)}; waiting on 127.0.0.1:{port}", flush=True)
        if ready:
            ready()
        while True:
            connection, _ = server.accept()
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with connection, connection.makefile("rwb") as stream:
                _play(stream, policy, vocab, wanted, temperature)


def _play(stream, policy: Policy, vocab: dict, wanted: tuple[str, ...], temperature: float) -> None:
    hello = json.loads(stream.readline() or "{}")
    live = Live(policy, vocab, wanted, float(hello.get("entityRadius", 24.0)), temperature)
    print(f"game connected: {hello}", flush=True)
    spent, slowest = 0.0, 0.0
    try:
        for line in stream:
            started = time.perf_counter()
            reply = live.step(json.loads(line))
            stream.write(json.dumps(reply).encode() + b"\n")
            stream.flush()
            took = time.perf_counter() - started
            spent, slowest = spent + took, max(slowest, took)
            if live.ticks % 200 == 0:
                print(f"tick {live.ticks}  {spent / 200 * 1000:.1f} ms a tick, slowest {slowest * 1000:.0f} ms  "
                      f"goal {reply.get('goal')}  keys {reply['keys']}", flush=True)  # fmt: skip
                spent, slowest = 0.0, 0.0
    except (ConnectionError, json.JSONDecodeError) as error:
        print(f"connection lost: {error}", flush=True)
    print(f"game disconnected after {live.ticks} ticks", flush=True)
