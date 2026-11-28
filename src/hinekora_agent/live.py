"""The policy playing: the recorder's tick lines come in over a local socket, the next input goes back.

The mod sends exactly what it writes to a recording, so the features here are the ones the policy
was trained on, computed by the same code. What hindsight gave in training is decided here by a
sequencer: pick a block of a wanted kind, plan a way to a place it can be reached from, give GO
with a point a few blocks along that way, and BREAK once the block is within reach and in view.
"""

import json
import math
import os
import socket
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import geometry as geo
from .actions import KEYS, PITCH_MAX, YAW_MAX, bin_centres
from .dataset import BLOCK_KEYS, HELD, MOTION, SPRINTING, _lookup, mark_goal
from .features import AIM_REACH, DERIVED, INPUTS, NEIGHBOURS, SHAPES, Extractor, _in_sight, entity_kind, middle
from .labels import ATTACK, BREAK, CARROT, FAR, GO, REACH, USE, WARP, WARP_ITEM, WARP_JUMP, WARP_REACH, Goal
from .model import Config, Policy
from .plan import Ground, carrot
from .world import AIR, World

PORT = 25599
WARM_UP = 20  # ticks before the first input: the chunks around the player arrive over the first few
CANDIDATES = 12  # nearest wanted blocks tried, in order, until one can be walked to
SIGHT = 24  # blocks each way the sequencer looks and plans in
PATIENCE = 200  # ticks on one block, walking or mining, before trying another
ASTRAY = 60  # ticks of BREAK without the crosshair on the block before trying another
# ticks of BREAK with nothing of the block to hit from where the policy has put itself, before another is
# tried; HKA_UNSEEN=0 waits as long as ASTRAY does, as before this was counted
UNSEEN = int(os.environ.get("HKA_UNSEEN", "25"))
REPLAN = 40  # ticks between plans for the same block: other players change the world too
RETRY = 10  # ticks between looks around while there is nothing to mine
WARP_MIN = 14  # steps of the way left before a teleport is worth taking the item out for
WARP_NEAR = 6.0  # blocks from the eye a teleport is aimed at, at the least; at the most what the item carries
WARP_PATIENCE = 40  # ticks to get one done
WARP_REST = 100  # ticks without one after one that did not happen
NEAR = 6  # blocks each way that matter for whether a block in reach is in view
FIGHT = 6.0  # blocks from the eye a mob is fought from: the ATTACK ticks of the recordings begin about there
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
# what an item to mine with is called, for when nobody says which slot it is in
TOOLS = ("DRILL", "PICKAXE", "GAUNTLET", "PICKONIMBUS", "_AXE", "TREECAPITATOR")
WEAPONS = ("SWORD", "BLADE", "KATANA", "DAGGER", "SCYTHE", "CLEAVER", "HYPERION", "CLAYMORE")
STEPS = ("fwd", "back", "left", "right", "jump")  # the keys that move the eye
NUDGE_FROM, NUDGE_SPEED, NUDGE_ASIDE = 1.0, 0.03, 10.0  # blocks to the goal; blocks a tick; degrees off its bearing
FACES = tuple(0.4 * np.array(side, dtype=np.float64) for side in NEIGHBOURS)  # a block's middle to inside each face
# HKA_STRESS, a comma-separated list: play as if these had names the policy has never seen. "blocks": every
# block; "scenery": every block but the kinds to mine; "items": every item; "ents": every kind of entity
STRESS = "HKA_STRESS"


def teleporter(extractor: Extractor) -> tuple[int, float]:
    """The hotbar slot of an item that teleports and how far it carries; (-1, 0.0) with none there."""
    names = {index: name for name, index in extractor.items.items()}
    for slot, item in enumerate(extractor.state.hotbar):
        if reach := WARP_REACH.get(names.get(item, "")):
            return slot, reach
    return -1, 0.0


def block_names(kinds: list[str]) -> tuple[str, ...]:
    """"tungsten" -> its blocks; a block id stands for itself."""
    return tuple(name for kind in kinds for name in ALIASES.get(kind, (kind,)))


def _setting(name: str, default):
    """A play-time setting: `HKA_<NAME>` from the environment if it is there. `cli.py` puts its flags there
    before this module is first imported, so that the processes an exam starts play the same way."""
    return type(default)(os.environ.get(f"HKA_{name}", default))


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
    # The helping hands (README): code that makes the input the policy stalls on. Each is off at 0, and
    # `ALONE` is all of them off: what the policy does by itself.
    # degrees: a teleport is not clicked while the landing is further than this to one side. The player clicks
    # within 5 degrees of it 19 times in 20; the policy, left to it, clicks before it has turned. Off: held to
    # 5 degrees it lands no nearer where the player did (30% within 3 blocks against 32%) and one time in
    # seven never clicks
    gate: float = _setting("GATE", 0.0)
    # degrees: with the block or mob of the command in reach of a click, the crosshair off it by no more than
    # this, and still off it after `patience` ticks, the turn is `share` of the way to the part of it that
    # shows, whatever the policy says. Left alone the policy sits a degree off a block for seconds at a time,
    # its expected turn too small to be a turn: this is the hand of the teaching (rl.teach) at play time, for
    # any target a command can have
    assist: float = _setting("ASSIST", 30.0)
    patience: int = _setting("PATIENCE", 1)
    share: float = _setting("SHARE", 0.6)
    # ticks: told to GO somewhere over a block away and not moved for this long, the forward key goes down and
    # the view turns to where it is told to go; walking into something it jumps. The policy sent on a short
    # walk between two blocks stands, drill held, as the player did for a moment before each one
    nudge: int = _setting("NUDGE", 8)
    # ticks: the command names a slot, another is in hand and has been for this long, and the slot is taken.
    # The recordings have each item in one slot for ten hours; with the hotbar in another order the policy
    # takes the slot it is asked for four times in ten
    take: int = _setting("TAKE", 4)
    # the sprint key is down all the time, whatever the policy gives it: what toggle sprint does for the player
    # who recorded, 92% of whose walking is sprinting. Not a help: a key the policy is not asked for. 0: its own
    sprint: int = _setting("SPRINT", 1)


ALONE = {"gate": 0.0, "assist": 0.0, "nudge": 0, "take": 0}  # Decode(**ALONE): no help


class Sequencer:
    """Turns "mine this kind" into the command for each tick."""

    def __init__(self, kinds: tuple[str, ...], tool: int | None = None, mobs: tuple[str, ...] = (),
                 weapon: int | None = None) -> None:  # fmt: skip
        self.kinds = kinds
        self.tool = tool  # the hotbar slot to mine with; None: `Live` takes the first tool on the hotbar
        self.mobs = mobs  # kinds of entity to kill, as `features.entity_kind` names them
        self.weapon = weapon  # the slot to hit them with; None: `Live` takes the first weapon on the hotbar
        self.mob: int | None = None  # the one being fought or headed for
        self.gone = 0  # mobs that were being fought and are no longer there: killed, mostly
        self.warp_slot = -1  # the slot of the teleport item
        self.warp_reach = WARP_REACH[WARP_ITEM]  # and how far it carries
        self.spot: tuple[float, ...] | None = None  # where to stand for the block: the end of the way planned to it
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
        self.unseen = 0  # ticks of BREAK in a row with no part of the block that a click would reach; `Live` counts
        self.destination: np.ndarray | None = None  # where to head when nothing to mine is in sight
        self.can_warp = False  # the teleport item is on the hotbar
        self.warp: tuple[float, float, float] | None = None  # where the teleport under way should land
        self.warping = 0  # ticks on it
        self.rest = 0  # ticks until the next one may be tried
        self.warps = 0
        self.last: np.ndarray | None = None  # where the player was a tick ago
        self.far: tuple[float, float, float] | None = None

    def goal(self, world: World, tick: dict, ents=()) -> Goal | None:
        """The command for this tick. `far` is then where the walk is heading: further down the way, or the goal.
        `ents` are the entities the recorder wrote this tick, for a sequencer with mobs to kill."""
        self.far = None
        goal = (self._fight(world, tick, ents) if self.mobs else None) or self._goal(world, tick)
        if self.far is None and goal.command not in (BREAK, ATTACK):  # a walk with no way heads for its goal
            self.far = goal.point
        return goal

    def _fight(self, world: World, tick: dict, ents) -> Goal | None:
        """ATTACK for the wanted mob that is nearest, once it is close with nothing solid between; it stays the
        one until it is gone. One further off is where to head while there is nothing to mine. Getting close
        and hitting are the policy's, as they were the player's."""
        pos = np.array(tick["p"], dtype=np.float64)
        eye = pos + (0.0, geo.EYE_SNEAKING if tick.get("snk") else geo.EYE, 0.0)
        wanted = {entity["e"]: entity for entity in ents if entity_kind(entity) in self.mobs}  # nearest first
        if self.mob is not None and self.mob not in wanted:
            self.mob, self.gone = None, self.gone + 1
        if not wanted:
            return None
        mob = wanted[self.mob] if self.mob is not None else next(iter(wanted.values()))
        body = middle(mob)
        centre = np.floor(pos).astype(int)
        cell = tuple(int(v) for v in np.floor(body))
        if np.linalg.norm(body - eye) <= FIGHT and _in_sight(world.cube(*centre, NEAR), world.open(), eye, centre,
                                                             cell, NEAR):  # fmt: skip
            self.mob = mob["e"]
            return Goal(ATTACK, tuple(body.tolist()), slot=-1 if self.weapon is None else self.weapon, entity=self.mob)
        if self.block is None:
            self.destination = np.array(mob["p"], dtype=np.float64)
        return None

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
            self.spot = None
        self._follow(world, tick)
        hidden = UNSEEN and self.unseen > UNSEEN
        if self.block is not None and (self.age > PATIENCE or self.astray > ASTRAY or hidden):
            self.avoid[self.block] = 3 * PATIENCE
            self.block, self.planned, self.breaking, self.astray = None, REPLAN, False, 0
            self.spot = None
        if self.planned >= (REPLAN if self.block is not None else RETRY):
            view = geo.direction(np.array(tick["r"][0]), np.array(tick["r"][1]))
            self._choose(world, world.cube(*centre, SIGHT), world.open(), pos, eye, centre, view)
        if self.block is None and self.way:
            return self._along(world, pos, eye, centre)  # nothing to mine in sight: on towards where there is
        if self.block is None:
            return Goal(GO, tuple(pos.tolist()))  # and nowhere to go: stay put, as a player with no plan does
        middle = np.array(self.block) + 0.5
        # BREAK from five blocks, as the labels have it. A click reaches four and a half; beginning only from
        # 4.3 with a way still to walk mined no more (13.6 blocks against 13.8)
        if np.linalg.norm(middle - eye) <= REACH:
            near = world.cube(*centre, NEAR)
            if self.breaking or self._shows(near, world.open(), eye, centre, self.block):
                self.breaking = True
                tool = -1 if self.tool is None else self.tool
                if self.spot is None:  # mined from where the way to it ends; with no way, from right here
                    self.spot = tuple(float(v) for v in (self.way[-1] if self.way else pos))
                return Goal(BREAK, tuple(middle.tolist()), self.block, self.kind, tool, stand=self.spot)
        self.breaking = False
        if not self.way:
            return Goal(GO, tuple(middle.tolist()))  # no way known: head for it and let a new plan sort it out
        return self._along(world, pos, eye, centre)

    @staticmethod
    def _shows(cube, air, eye, centre, block) -> bool:
        """Some of the block is in view from the eye as it is: its middle, or the middle of one of its faces.
        The way to it was planned for an eye at standing height over the middle of a cell; the policy mines
        sneaking, a third of a block lower, and stands where it stands. Asking for the middle alone left it
        at the end of the way, the block in reach and half in view, and no BREAK for ten seconds."""
        middle = np.array(block) + 0.5
        if _in_sight(cube, air, eye, centre, block, NEAR):
            return True
        return any(_in_sight(cube, air, eye, centre, block, NEAR, middle + side) for side in FACES)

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
            return Goal(WARP, self.warp, slot=self.warp_slot)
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
            if WARP_NEAR <= np.linalg.norm(point - eye) <= self.warp_reach:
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
                self.way, self.spot = [], None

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
            self.warp = self.spot = None  # that teleport was on the way to the other one, and so was the place to stand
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
        """Feet positions from `start` to the nearest place the block can be mined from; None if there is none.

        The places near enough are looked at nearest first, by steps from `start`, and the first the block
        shows from is the one: looking at every place round every block took a tick that plans up to 50 ms."""
        if start is None:
            return None
        local = np.array(block)[[1, 2, 0]] - centre[[1, 2, 0]] + SIGHT  # (y, z, x) in the cube
        low, high = np.maximum(local - 5, 1), np.minimum(local + 6, len(cube) - 1)
        steps = ground.steps(start)[low[0] : high[0], low[1] : high[1], low[2] : high[2]]
        cells = np.argwhere(steps >= 0) + low  # every place there is a way to stands
        feet = cells[:, [2, 0, 1]] - SIGHT + centre + (0.5, 0.0, 0.5)
        near = np.linalg.norm(np.array(block) + 0.5 - feet - (0.0, geo.EYE, 0.0), axis=1) <= REACH - 1.0
        cells, feet = cells[near], feet[near]
        for index in np.argsort(steps[tuple((cells - low).T)], kind="stable").tolist():
            # in view standing and sneaking: the policy mines sneaking, as the player does
            if all(_in_sight(cube, air, feet[index] + (0.0, up, 0.0), centre, block, SIGHT)
                   for up in (geo.EYE, geo.EYE_SNEAKING)):  # fmt: skip
                spot = np.zeros(cube.shape, dtype=bool)
                spot[tuple(cells[index])] = True
                way = ground.path(start, spot)
                return [np.array([x, y, z]) - SIGHT + centre + (0.5, 0.0, 0.5) for y, z, x in way] or None
        return None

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
                 decode: Decode = Decode(), seed: int | None = None, mobs: tuple[str, ...] = ()) -> None:  # fmt: skip  # noqa: B008
        self.policy, self.vocab, self.decode = policy, vocab, decode
        self.blind = bool(vocab.get("blind"))  # trained without its own motion: it must not see it here either
        self.sprint_unseen = vocab.get("sprint") == "held"  # nor whether it is sprinting, if that was not its to say
        self.extractor = Extractor(entity_range)
        # a policy that was never told to hit a mob is not sent after one
        self.sequencer = Sequencer(kinds, mobs=mobs if vocab.get("commands", BREAK) >= ATTACK else ())
        self.plans: list[dict[str, torch.Tensor]] = []  # expected turns per tick ahead, newest first
        self.down = torch.zeros(len(KEYS), dtype=torch.bool)
        self.memory: torch.Tensor | None = None
        self.luck: dict[str, float] = {}
        self.rng = torch.Generator()
        if seed is not None:
            self.rng.manual_seed(seed)
        self.ticks = 0
        self._blocks = self._items = self._kinds = np.zeros(0, dtype=np.int64)
        self.idle = 0  # ticks in a row sent somewhere and not moving
        self.wrong = 0  # ticks in a row with another slot in hand than the command's
        self.off = 0  # ticks in a row with the crosshair off a target that could be hit
        self.held, self.holding = None, False  # the target the aim was last helped onto, and whether it was
        self.stress = {name for name in os.environ.get(STRESS, "").split(",") if name}
        # "slots": the policy sees the hotbar three slots round from where it is, is asked for slots that way
        # round and has its answer turned back, as if every item had been moved
        self.dealt = (np.arange(9) + 3) % 9 if "slots" in self.stress else None
        self.keep = set(kinds)  # "scenery": these keep their names

    @torch.no_grad()
    def step(self, tick: dict) -> dict:
        """The input for the next tick: keys to hold, degrees to turn, the hotbar slot."""
        extractor = self.extractor
        extractor.apply(tick)
        self.ticks += 1
        if "p" not in tick or extractor.state.screen:
            return IDLE
        hotbar = extractor.state.hotbar
        if self.vocab.get("commands", BREAK) >= WARP:  # an older policy has never been told to teleport
            slot, reach = teleporter(extractor)
            self.sequencer.can_warp, self.sequencer.warp_slot = slot >= 0, slot
            if reach:
                self.sequencer.warp_reach = reach
        for hand, called in (("tool", TOOLS), ("weapon", WEAPONS)):
            if getattr(self.sequencer, hand, 0) is None:  # nobody said which slot: the first such item there is
                names = {index: name for name, index in extractor.items.items()}
                found = [slot for slot, item in enumerate(hotbar) if any(t in names.get(item, "") for t in called)]
                setattr(self.sequencer, hand, found[0] if found else tick.get("slot", 0))
        goal = self.sequencer.goal(extractor.world, tick, extractor.state.ents)
        row = extractor.observe(tick, goal, self.sequencer.far if self.vocab.get("free") else None)
        hidden = goal.command == BREAK and row["aim"][4] < 0.5  # told to mine what cannot be hit from here
        self.sequencer.unseen = getattr(self.sequencer, "unseen", 0) + 1 if hidden else 0
        self.seen = self._tensors(row)  # kept for whoever wants to learn from this tick
        logits, self.memory = self.policy(self.seen, self.memory)
        if self.ticks <= WARM_UP:
            return IDLE | {"slot": tick.get("slot", 0)}
        first = {name: values[0, 0, 0] for name, values in logits.items()}
        if self.decode.camera == "ensemble":
            plan = {name: torch.softmax(logits[name][0, 0], -1) @ torch.from_numpy(bin_centres(limit)).float()
                    for name, limit in (("yaw", YAW_MAX), ("pitch", PITCH_MAX))}  # fmt: skip
            self.plans = [plan, *self.plans][: self.decode.ensemble]
        keys = self._keys(first["keys"])
        if self.decode.sprint and "sprint" not in keys:
            keys.append("sprint")
            self.down[KEYS.index("sprint")] = True
        if self.decode.gate and goal.command == WARP and "use" in keys:
            aside = abs(math.degrees(math.atan2(float(row["goal"][6]), float(row["goal"][7]))))
            if aside > self.decode.gate:  # not aimed yet: the click waits, the turn goes on
                keys.remove("use")
                self.down[KEYS.index("use")] = False
        yaw, pitch = self._turn("yaw", first["yaw"], YAW_MAX), self._turn("pitch", first["pitch"], PITCH_MAX)
        helped, kept = self._assist(goal, row), None
        if helped is not None:
            yaw, pitch = helped
        elif (kept := self._stay(goal, row, tick, yaw, pitch)) is not None:
            yaw, pitch = kept
            for key in STEPS:  # the view turns as the policy turns it; the feet stay where the block can be hit from
                if key in keys:
                    keys.remove(key)
                    self.down[KEYS.index(key)] = False
        if (helped or kept) and goal.command == BREAK and "attack" not in keys:
            keys.append("attack")  # and the drill stays on it, as the teaching has it
            self.down[KEYS.index("attack")] = True
        yaw = self._nudge(goal, row, tick, keys, yaw)
        held = tick.get("slot", 0)
        slot = self._slot(first["slot"], held if self.dealt is None else int(self.dealt[held]))
        slot = slot if self.dealt is None else int(np.argsort(self.dealt)[slot])
        self.wrong = self.wrong + 1 if goal.slot >= 0 and held != goal.slot else 0
        if self.decode.take and self.wrong:
            if self.wrong > self.decode.take:
                slot = goal.slot  # asked for long enough: taken
            click = "use" if goal.command in (USE, WARP) else ("attack" if goal.command == ATTACK else None)
            if click in keys:  # and no click with the wrong thing in hand: it would be another item's
                keys.remove(click)
                self.down[KEYS.index(click)] = False
        return {
            "keys": keys,
            "slot": slot,
            "yaw": yaw,
            "pitch": pitch,
            "goal": [goal.command, *(round(v, 2) for v in goal.point)] if goal else None,
        }

    def _nudge(self, goal: Goal, row: dict, tick: dict, keys: list[str], yaw: float) -> float:
        """Sets a walk that has not started going: forward down, the view turned towards the goal, a jump when
        something is in the way. Changes `keys` in place and returns the turn. See `Decode.nudge`."""
        away = float(np.expm1(row["goal"][5] * 4.0))  # blocks to the goal
        speed = math.hypot(*(tick.get("v") or (0.0, 0.0, 0.0))[::2])
        waiting = self.decode.nudge and goal.command == GO and away > NUDGE_FROM
        self.idle = self.idle + 1 if waiting and (speed < NUDGE_SPEED or "hc" in tick) else 0
        if self.idle <= self.decode.nudge:
            return yaw
        aside = math.degrees(math.atan2(float(row["goal"][6]), float(row["goal"][7])))  # the goal's bearing
        for key, down in (("fwd", True), ("back", False), ("jump", "hc" in tick and tick.get("og", True))):
            if down and key not in keys:
                keys.append(key)
            elif not down and key in keys and key != "jump":
                keys.remove(key)
            self.down[KEYS.index(key)] = key in keys
        return round(max(-YAW_MAX, min(YAW_MAX, self.decode.share * aside)), 3) if abs(aside) > NUDGE_ASIDE else yaw

    def _assist(self, goal: Goal, row: dict) -> tuple[float, float] | None:
        """The turn that takes the crosshair most of the way to the command's block or mob, once the policy has
        had its ticks to get there; None while it is the policy's to turn. See `Decode.assist`."""
        aim, decode = row["aim"], self.decode
        if not decode.assist:
            return None
        turn, tilt = float(aim[0]) * 45.0, float(aim[1]) * 45.0
        target = goal.block if goal.block is not None else goal.entity  # what to put the crosshair on, if anything
        if target != self.held:
            self.held, self.holding = target, False
        on = row["look"][3] > 0.5
        off = target is not None and aim[4] > 0.5 and not on and 0.0 < math.hypot(turn, tilt) <= decode.assist
        self.off = self.off + 1 if off else 0
        if self.off <= (0 if self.holding else decode.patience):
            return None
        self.holding = True  # from here to the end of this target the crosshair is kept on it
        turn = max(-YAW_MAX, min(YAW_MAX, decode.share * turn))  # no faster than the fastest the player turns
        tilt = max(-PITCH_MAX, min(PITCH_MAX, decode.share * tilt))
        return round(turn, 3), round(tilt, 3)

    def _stay(self, goal: Goal, row: dict, tick: dict, yaw: float, pitch: float) -> tuple[float, float] | None:
        """On a block the aim had to be put on, the policy's own turn as far as it leaves the crosshair on the
        block: all of it, half of it, or none, whichever is the most that does, looked at from where the eye
        is and from where it is being carried to. The player turns on half the ticks they are on a block, a
        degree or so, on the way to the next one; so does the policy, and that turn is what took it off a
        block that then never went. None when this is not such a tick.

        The feet are held meanwhile (`step`). With the view kept still as well it mined 15.1 blocks and with
        only this 15.2, turning on as many of those ticks as the player does; with the feet left to the policy
        too, 12.7: a step carries the crosshair off further than a look ahead by the speed it has can tell."""
        if not (self.decode.assist and self.holding and goal.block is not None and row["look"][3] > 0.5):
            return None
        world, block = self.extractor.world, tuple(goal.block)
        eye = np.array(tick["p"], dtype=np.float64) + (0.0, geo.EYE_SNEAKING if tick.get("snk") else geo.EYE, 0.0)
        carried = np.array(tick.get("v") or (0.0, 0.0, 0.0), dtype=np.float64)
        if tick.get("og", True):
            carried[1] = 0.0  # standing: the pull down is not a fall
        eyes = (eye, eye + carried) if carried.any() else (eye,)
        for share in (1.0, 0.5, 0.0):
            tilt = min(max(tick["r"][1] + share * pitch, -90.0), 90.0)
            heading = geo.direction(np.array(tick["r"][0] + share * yaw), np.array(tilt))
            if all((found := world.sight(at, heading, AIM_REACH)) is not None and found[0] == block for at in eyes):
                return round(share * yaw, 3), round(share * pitch, 3)
        return 0.0, 0.0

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

    def _tables(self) -> None:
        """Local ids -> the policy's vocabulary, made again whenever the game has shown something new."""
        names, items, kinds = self.extractor.world.names, self.extractor.items, self.extractor.kinds
        stress = self.stress
        if len(self._blocks) != len(names):
            known = self.vocab["blocks"]
            if "blocks" in stress or "scenery" in stress:  # only air, the archetypes and what is kept have a name
                kept = self.keep if "scenery" in stress else ()
                known = [name if name in AIR or name.startswith("?") or name in kept else "" for name in known]
            self._blocks = _lookup(names, known, blocks=True)
        if len(self._items) != len(items):
            self._items = _lookup(list(items), self.vocab["items"])
            self._items = np.minimum(self._items, 1) if "items" in stress else self._items
        if len(self._kinds) != len(kinds):
            self._kinds = _lookup(list(kinds), self.vocab.get("ents", ["", "?"]))
            self._kinds = np.minimum(self._kinds, 1) if "ents" in stress else self._kinds

    def _tensors(self, row: dict) -> dict[str, torch.Tensor]:
        self._tables()
        row = dict(row)
        mark_goal(row)  # on the game's own ids: exact whatever the vocabulary makes of them
        out = {}
        for key in INPUTS:
            value = np.asarray(row[key], dtype=(SHAPES | DERIVED)[key][1])
            if key in BLOCK_KEYS:
                value = self._blocks[value]
            elif key == "hotbar":
                value = self._items[value]
            elif key == "ent_kind":
                value = self._kinds[value]
            elif key == "self" and (self.blind or self.sprint_unseen):
                value = value.copy()
                value[MOTION if self.blind else SPRINTING] = 0.0
            elif value.dtype in (np.uint8, np.uint16):
                value = value.astype(np.int64)
            if self.dealt is not None:  # the hotbar as if every item were three slots on
                if key == "hotbar":
                    value = value[np.argsort(self.dealt)]
                elif key == "self":
                    value = value.copy()
                    value[HELD] = value[HELD][np.argsort(self.dealt)]
                elif key == "goal_slot" and value > 0:
                    value = self.dealt[value - 1] + 1
            out[key] = torch.as_tensor(np.array(value))[None, None]
        return out


def load_policy(checkpoint: Path) -> tuple[Policy, dict]:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    policy = Policy(Config(**saved["config"]))
    policy.load_state_dict(saved["model"])
    policy.eval()
    with torch.no_grad():  # the first pass is slow; the game should not be the one waiting for it
        policy({key: torch.zeros((1, 1, *shape), dtype=_KINDS[np.dtype(kind).kind])
                for key, (shape, kind) in (SHAPES | DERIVED).items()})  # fmt: skip
    return policy, saved["vocab"]


def serve(checkpoint: Path, kinds: list[str], port: int = PORT, decode: Decode = Decode(),
          ready=None, mobs: tuple[str, ...] = ()) -> None:  # fmt: skip  # noqa: B008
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
                _play(stream, policy, vocab, kinds, decode, mobs)


def _play(stream, policy: Policy, vocab: dict, kinds: list[str], decode: Decode, mobs: tuple[str, ...] = ()) -> None:
    hello = json.loads(stream.readline() or "{}")
    # the game's menu says what to go for, and an empty list of kinds is its menu set to mine nothing; --kind
    # and --mob are for a game that does not say. With mobs to kill and no kind named, nothing is mined
    mobs = tuple(hello.get("mobs") or mobs)
    wanted = block_names(hello["kinds"] if "kinds" in hello else ([] if mobs and not kinds else kinds))
    live = Live(policy, vocab, wanted, float(hello.get("entityRadius", 24.0)), decode, mobs=mobs)
    for hand in ("tool", "weapon"):  # the slots, if the game says them
        if hello.get(hand) is not None:
            setattr(live.sequencer, hand, int(hello[hand]))
    print(f"game connected: {hello}; going for {', '.join((*wanted, *mobs))[:200]}", flush=True)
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
