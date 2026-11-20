"""A stand-in for the game, to watch a policy play without one.

It starts from a moment in a recorded session: the world as it was, the player where they stood.
From there the policy's inputs move a player with vanilla walking physics, turn the view, and
break a wanted block after it has been hit for long enough. Each tick comes out as a recorder
line, so the policy sees it through the same code as in the game.

It is not the game. Every block is a whole cube, nobody else is there, items do nothing and
nothing fights back. It answers "does the policy get to the block and mine it", not "is it safe".
"""

import itertools
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import geometry as geo
from .live import Decode, Live
from .model import Policy
from .session import load_meta, read_ticks
from .world import World

HALF, HEIGHT = 0.3, 1.8
GRAVITY, DRAG = 0.08, 0.98
SLIP = 0.6 * 0.91  # what is left of the speed after a tick on the ground
REACH = 4.5
GONE = "minecraft:bedrock"  # what Hypixel leaves where an ore was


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
                 break_ticks: int = 15) -> None:  # fmt: skip
        self.world, self.player, self.breakable = world, player, set(breakable)
        self.speed, self.break_ticks = speed, break_ticks
        self.digging: tuple[int, int, int] | None = None
        self.hits = 0
        self.broken = 0
        self.time = 0

    def _solid(self, low: np.ndarray, high: np.ndarray) -> bool:
        air = self.world.air()
        spans = (range(int(np.floor(a)), int(np.floor(b)) + 1) for a, b in zip(low, high, strict=True))
        return any(not air[self.world.block(*cell)] for cell in itertools.product(*spans))

    def _blocked(self, pos: np.ndarray) -> bool:
        return self._solid(pos - (HALF, 0.0, HALF), pos + (HALF, HEIGHT, HALF) - 1e-9)

    def _move(self) -> bool:
        """One tick of motion, an axis at a time; True if a wall stopped it."""
        player, hit_wall = self.player, False
        for axis in (1, 0, 2):
            step = np.zeros(3)
            step[axis] = player.vel[axis]
            if not self._blocked(player.pos + step):
                player.pos = player.pos + step
                if axis == 1:
                    player.on_ground = False
                continue
            if axis == 1:
                player.on_ground = player.vel[1] < 0
                if player.on_ground:
                    player.pos[1] = np.floor(player.pos[1] + step[1]) + 1.0
            else:
                hit_wall = True  # stop flush against it, not a step short
                edge = player.pos[axis] + step[axis] + np.sign(step[axis]) * HALF
                player.pos[axis] = np.floor(edge) + (1 if step[axis] < 0 else 0) - np.sign(step[axis]) * (HALF + 1e-7)
            player.vel[axis] = 0.0
        return hit_wall

    def _look(self) -> dict | None:
        player = self.player
        eye = player.pos + (0.0, geo.EYE, 0.0)
        heading = geo.direction(np.array(player.yaw), np.array(player.pitch))
        for distance in np.arange(0.05, REACH, 0.05):
            cell = tuple(int(v) for v in np.floor(eye + heading * distance))
            block = self.world.block(*cell)
            if not self.world.air()[block]:
                return {"b": list(cell), "id": self.world.names[block], "f": "north", "d": round(float(distance), 2)}
        return None

    def tick(self, action: dict) -> dict:
        """Plays one tick with the given keys, turn and slot; returns the recorder line for it."""
        player, keys = self.player, set(action.get("keys", ()))
        events = [] if self.time else [{"k": "ents", "v": []}]  # nobody else is here
        player.yaw += action.get("yaw", 0.0)
        player.pitch = float(np.clip(player.pitch + action.get("pitch", 0.0), -90.0, 90.0))
        player.slot = action.get("slot", player.slot)
        sneak = "sneak" in keys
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
        target = tuple(look["b"]) if look and "attack" in keys and look["id"] in self.breakable else None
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


def rollout(policy: Policy, vocab: dict, session: Path, start: int, kinds: tuple[str, ...], ticks: int,
            decode: Decode = Decode(), seed: int = 0, speed: float = 0.1, break_ticks: int = 15) -> dict:  # fmt: skip  # noqa: B008
    """Replays `session` up to tick `start`, then lets the policy play the sim for `ticks`. Returns what happened."""
    meta = load_meta(session)
    live = Live(policy, vocab, kinds, float(meta.get("sampling", {}).get("entityRadius", 24.0)), decode, seed)
    last = None
    for tick in itertools.islice(read_ticks(session), start + 1):
        live.step(tick)
        last = tick if "p" in tick else last
    if last is None:
        raise ValueError(f"no player in {session.name} up to tick {start}")
    world = live.extractor.world  # shared: the sim changes it and tells the policy through "blk" events too
    sim = Sim(world, Player(np.array(last["p"], dtype=np.float64), *last["r"], slot=last.get("slot", 0)),
              kinds, speed, break_ticks)  # fmt: skip
    action = {"keys": [], "yaw": 0.0, "pitch": 0.0}
    trace = {"pos": [], "yaw": [], "pitch": [], "command": [], "keys": [], "on_goal": [], "wall": []}
    for _ in range(ticks):
        line = sim.tick(action)
        action = live.step(line)
        goal = action.get("goal")
        block = live.sequencer.block
        trace["pos"].append(line["p"])
        trace["yaw"].append(action["yaw"])
        trace["pitch"].append(action["pitch"])
        trace["command"].append(goal[0] if goal else 0)
        trace["keys"].append(action["keys"])
        trace["on_goal"].append(bool(block and line.get("look", {}).get("b") == list(block)))
        trace["wall"].append("hc" in line)
    return summarise(trace) | {"broken": sim.broken}


def summarise(trace: dict) -> dict:
    pos, yaw, command = np.array(trace["pos"]), np.array(trace["yaw"]), np.array(trace["command"])
    steps = np.linalg.norm(np.diff(pos[:, [0, 2]], axis=0), axis=1)
    pressed = {key: sum(key in keys for keys in trace["keys"]) for key in ("fwd", "jump", "attack", "sneak", "sprint")}
    return {
        "ticks": len(command), "go": int((command == 1).sum()), "break": int((command == 2).sum()),
        "idle": int((command == 0).sum()), "walked": round(float(steps.sum()), 1),
        "wall": int(np.sum(trace["wall"])), "on_goal": int(np.sum(trace["on_goal"])),
        "turn": round(float(np.abs(yaw).mean()), 2),  # degrees a tick
        "jitter": round(float(np.abs(np.diff(yaw)).mean()), 2),  # how much the turn changes tick to tick
        "flips": round(float((np.sign(yaw[1:]) * np.sign(yaw[:-1]) < 0).mean()), 3),  # share of ticks reversing
        **pressed,
    }  # fmt: skip
