"""The world as the client had it, rebuilt from "chunk" and "blk" events."""

import base64
import functools

import numpy as np

AIR = ("minecraft:air", "minecraft:cave_air", "minecraft:void_air")
SIDE = 16
# blocks a player walks and looks through; the features do not use this (there, anything but air is solid)
THIN = (
    "minecraft:light", "minecraft:torch", "minecraft:wall_torch", "minecraft:redstone_torch",
    "minecraft:rail", "minecraft:tripwire", "minecraft:string", "minecraft:short_grass", "minecraft:fern",
)  # fmt: skip


def bare(name: str) -> str:
    """"minecraft:oak_stairs[facing=north]" -> "minecraft:oak_stairs"."""
    cut = name.find("[")
    return name if cut < 0 else name[:cut]


def shaped(name: str) -> str:
    """The block id with only what decides how high it stands: snow keeps its layers, a slab or stairs in the
    lower half of the block says so. The tunnels are ramps of snow layers; without them every ramp is a step."""
    base = bare(name)
    if base == "minecraft:snow":
        at = name.find("layers=")
        return f"{base}[layers={name[at + 7] if at >= 0 else 1}]"
    if base.endswith("_slab") and "type=bottom" in name:
        return base + "[type=bottom]"
    if base.endswith("_stairs") and "half=bottom" in name:
        return base + "[half=bottom]"
    return base


def arms(name: str) -> str | None:
    """Which ways a pane or bars reach out from the post in its middle, as letters of "nesw"; None for any
    other block. A pane is two sixteenths thick: seen edge-on most of its cell is open."""
    if not bare(name).endswith(("_pane", "iron_bars")):
        return None
    return "".join(side[0] for side in ("north", "east", "south", "west") if f"{side}=true" in name)


PANE_LOW, PANE_HIGH = 7 / 16, 9 / 16


def in_pane(reach: str, x: float, z: float) -> bool:
    """Whether a point of the cell, 0 to 1 each way, is inside a pane that reaches out as `reach` says."""
    low, high = PANE_LOW, PANE_HIGH
    if low <= x <= high:
        return low <= z <= high or (z < low and "n" in reach) or (z > high and "s" in reach)
    return low <= z <= high and ((x < low and "w" in reach) or (x > high and "e" in reach))


@functools.cache
def body(reach: str | None) -> np.ndarray:
    """Points [N, 3] spread through a block's cell, a little inside its surface: the whole cube for
    None, else the post and arms of a pane that reaches out as `reach` says."""
    edge = 0.04
    along = np.linspace(edge, 1.0 - edge, 7)
    if reach is None:
        return np.stack(np.meshgrid(along, along, along, indexing="ij"), -1).reshape(-1, 3)
    thin = np.array([PANE_LOW + edge, 0.5, PANE_HIGH - edge])
    spans = {"": (thin, thin), "n": (thin, along[along < PANE_LOW]), "s": (thin, along[along > PANE_HIGH]),
             "w": (along[along < PANE_LOW], thin), "e": (along[along > PANE_HIGH], thin)}  # fmt: skip
    parts = [np.stack(np.meshgrid(spans[side][0], along, spans[side][1], indexing="ij"), -1).reshape(-1, 3)
             for side in ("", *reach)]  # fmt: skip
    return np.concatenate(parts)


def height(name: str) -> float:
    """How far up its cell a block of this `shaped` name stands in a walker's way, 0 for none."""
    base = bare(name)
    if base == "minecraft:snow":
        return (int(name[name.find("layers=") + 7]) - 1) / 8.0  # one layer is walked through
    if base in AIR or base in THIN or base.endswith(("_carpet", "_button")):
        return 0.0
    return 0.5 if name.endswith(("[type=bottom]", "[half=bottom]")) else 1.0  # stairs: their lower step


LIQUID = ("minecraft:water", "minecraft:lava", "minecraft:bubble_column")
# what a block is to a walker and a crosshair when its name says nothing to the policy: one it has never
# seen, or one whose name was hidden in training so that it learns to play by these alone
ARCHETYPES = ("?solid", "?half", "?thin", "?pane", "?snow", "?liquid", "?fence")


def archetype(name: str) -> str:
    """The entry of `ARCHETYPES` a block falls under; air is air."""
    base = bare(name)
    if base in AIR:
        return AIR[0]
    if base in ARCHETYPES:
        return base
    if base in LIQUID:
        return "?liquid"
    if base.endswith(("_pane", "iron_bars")):
        return "?pane"
    if base.endswith(("_fence", "_wall", "_fence_gate")):
        return "?fence"
    if base == "minecraft:snow":
        return "?snow"
    if height(shaped(name)) <= 0.0:
        return "?thin"
    return "?half" if base.endswith(("_slab", "_stairs")) else "?solid"


class World:
    """Blocks as small integers; `names[id]` is the `shaped` block id. Id 0 is air."""

    def __init__(self) -> None:
        self.names: list[str] = [AIR[0]]
        self._ids: dict[str, int] = {AIR[0]: 0}
        # (chunk x, chunk z) -> {section y -> int (whole section) or uint16 [y][z][x]}
        self._columns: dict[tuple[int, int], dict[int, int | np.ndarray]] = {}
        # (chunk x, chunk z) -> {(x, y, z) -> `arms` of the pane there}; the ids do not tell panes apart
        self._panes: dict[tuple[int, int], dict[tuple[int, int, int], str]] = {}
        self._air = np.ones(1, dtype=bool)
        self._open = np.ones(1, dtype=bool)
        self._height = np.zeros(1)

    def id_of(self, name: str) -> int:
        name = shaped(name)
        found = self._ids.get(name)
        if found is None:
            found = len(self.names)
            self._ids[name] = found
            self.names.append(name)
        return found

    def air(self) -> np.ndarray:
        """Lookup table: air()[id] is True for the air blocks."""
        if len(self._air) != len(self.names):
            self._air = np.array([n in AIR for n in self.names])
        return self._air

    def open(self) -> np.ndarray:
        """Lookup table: open()[id] is True for air and for blocks too thin to stand in the way."""
        if len(self._open) != len(self.names):
            self._open = np.array([height(n) <= 0.0 or bare(n) == "minecraft:snow" for n in self.names])
        return self._open

    def height(self) -> np.ndarray:
        """Lookup table: height()[id] is how far up its cell the block stands, see `height`."""
        if len(self._height) != len(self.names):
            self._height = np.array([height(n) for n in self.names])
        return self._height

    def clear(self) -> None:
        """A new world: nothing from the old one is there any more. Ids are kept."""
        self._columns.clear()
        self._panes.clear()

    def put_chunk(self, event: dict) -> None:
        column: dict[int, int | np.ndarray] = {}
        panes: dict[tuple[int, int, int], str] = {}
        for section in event["s"]:
            palette = np.array([self.id_of(n) for n in section["pal"]], dtype=np.uint16)
            if "idx" not in section:
                column[section["y"]] = int(palette[0])
                continue
            kind = np.uint8 if section["w"] == 1 else ">u2"
            raw = np.frombuffer(base64.b64decode(section["idx"]), dtype=kind)
            column[section["y"]] = palette[raw].reshape(SIDE, SIDE, SIDE)
            for index, name in enumerate(section["pal"]):
                if (reach := arms(name)) is not None:
                    for at in np.flatnonzero(raw == index).tolist():  # x fastest, then z, then y
                        cell = (event["x"] * SIDE + at % SIDE, section["y"] * SIDE + at // (SIDE * SIDE),
                                event["z"] * SIDE + at // SIDE % SIDE)  # fmt: skip
                        panes[cell] = reach
        self._columns[(event["x"], event["z"])] = column
        self._panes[(event["x"], event["z"])] = panes

    def set_block(self, x: int, y: int, z: int, name: str) -> None:
        column = self._columns.get((x >> 4, z >> 4))
        if column is None:
            return  # a change in a chunk that was never dumped cannot be placed
        section = column.get(y >> 4, 0)
        if not isinstance(section, np.ndarray):
            section = np.full((SIDE, SIDE, SIDE), section, dtype=np.uint16)
            column[y >> 4] = section
        section[y & 15, z & 15, x & 15] = self.id_of(name)
        panes = self._panes.setdefault((x >> 4, z >> 4), {})
        if (reach := arms(name)) is not None:
            panes[(x, y, z)] = reach
        else:
            panes.pop((x, y, z), None)

    def sight(self, eye: np.ndarray, heading: np.ndarray, reach: float, step: float = 0.025):
        """What a crosshair at `eye` looking along `heading` is on: (cell, block id, distance) of the first
        block within `reach` that stands in the way, None if there is none. Every block is a whole cube but a
        pane, which is as thin as in the game: beside it the line goes on to what is behind."""
        solid = ~self.open()
        clear = None  # the last cell found empty: most steps stay in the cell of the one before
        for distance in np.arange(step, reach, step):
            point = eye + heading * distance
            cell = (int(np.floor(point[0])), int(np.floor(point[1])), int(np.floor(point[2])))
            if cell == clear:
                continue
            block = self.block(*cell)
            arms_ = self.pane(*cell)
            if arms_ is not None:
                if in_pane(arms_, point[0] - cell[0], point[2] - cell[2]):
                    return cell, block, float(distance)
                continue  # past the pane's edge, though still in its cell: the next step may be in it
            if block < len(solid) and solid[block]:
                return cell, block, float(distance)
            clear = cell
        return None

    def pane(self, x: int, y: int, z: int) -> str | None:
        """The `arms` of the pane in this cell, None if it holds anything else."""
        return self._panes.get((x >> 4, z >> 4), {}).get((x, y, z))

    def block(self, x: int, y: int, z: int) -> int:
        section = self._columns.get((x >> 4, z >> 4), {}).get(y >> 4, 0)
        return int(section[y & 15, z & 15, x & 15]) if isinstance(section, np.ndarray) else section

    def cube(self, x: int, y: int, z: int, radius: int) -> np.ndarray:
        """Blocks around (x, y, z) as uint16 [y][z][x], side 2*radius+1. Unloaded space reads as air."""
        side = 2 * radius + 1
        out = np.zeros((side, side, side), dtype=np.uint16)
        x0, y0, z0 = x - radius, y - radius, z - radius
        for cx in range(x0 >> 4, ((x0 + side - 1) >> 4) + 1):
            for cz in range(z0 >> 4, ((z0 + side - 1) >> 4) + 1):
                column = self._columns.get((cx, cz))
                if not column:
                    continue
                xs = _overlap(cx * SIDE, x0, side)
                zs = _overlap(cz * SIDE, z0, side)
                for sy in range(y0 >> 4, ((y0 + side - 1) >> 4) + 1):
                    section = column.get(sy)
                    if section is None:
                        continue
                    ys = _overlap(sy * SIDE, y0, side)
                    if isinstance(section, np.ndarray):
                        out[ys[0], zs[0], xs[0]] = section[ys[1], zs[1], xs[1]]
                    else:
                        out[ys[0], zs[0], xs[0]] = section
        return out


def _overlap(section_start: int, cube_start: int, side: int) -> tuple[slice, slice]:
    """Where a 16-wide section and the cube share cells: (slice in the cube, slice in the section)."""
    low = max(section_start, cube_start)
    high = min(section_start + SIDE, cube_start + side)
    return slice(low - cube_start, high - cube_start), slice(low - section_start, high - section_start)
