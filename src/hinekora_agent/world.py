"""The world as the client had it, rebuilt from "chunk" and "blk" events."""

import base64

import numpy as np

AIR = ("minecraft:air", "minecraft:cave_air", "minecraft:void_air")
SIDE = 16
# blocks a player walks and looks through; the features do not use this (there, anything but air is solid)
THIN = (
    "minecraft:snow", "minecraft:light", "minecraft:torch", "minecraft:wall_torch", "minecraft:redstone_torch",
    "minecraft:rail", "minecraft:tripwire", "minecraft:string", "minecraft:short_grass", "minecraft:fern",
)  # fmt: skip


def bare(name: str) -> str:
    """"minecraft:oak_stairs[facing=north]" -> "minecraft:oak_stairs"."""
    cut = name.find("[")
    return name if cut < 0 else name[:cut]


class World:
    """Blocks as small integers; `names[id]` is the block id without properties. Id 0 is air."""

    def __init__(self) -> None:
        self.names: list[str] = [AIR[0]]
        self._ids: dict[str, int] = {AIR[0]: 0}
        # (chunk x, chunk z) -> {section y -> int (whole section) or uint16 [y][z][x]}
        self._columns: dict[tuple[int, int], dict[int, int | np.ndarray]] = {}
        self._air = np.ones(1, dtype=bool)
        self._open = np.ones(1, dtype=bool)

    def id_of(self, name: str) -> int:
        name = bare(name)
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
            self._open = np.array([n in AIR or n in THIN or n.endswith(("_carpet", "_button")) for n in self.names])
        return self._open

    def clear(self) -> None:
        """A new world: nothing from the old one is there any more. Ids are kept."""
        self._columns.clear()

    def put_chunk(self, event: dict) -> None:
        column: dict[int, int | np.ndarray] = {}
        for section in event["s"]:
            palette = np.array([self.id_of(n) for n in section["pal"]], dtype=np.uint16)
            if "idx" not in section:
                column[section["y"]] = int(palette[0])
                continue
            kind = np.uint8 if section["w"] == 1 else ">u2"
            raw = np.frombuffer(base64.b64decode(section["idx"]), dtype=kind)
            column[section["y"]] = palette[raw].reshape(SIDE, SIDE, SIDE)
        self._columns[(event["x"], event["z"])] = column

    def set_block(self, x: int, y: int, z: int, name: str) -> None:
        column = self._columns.get((x >> 4, z >> 4))
        if column is None:
            return  # a change in a chunk that was never dumped cannot be placed
        section = column.get(y >> 4, 0)
        if not isinstance(section, np.ndarray):
            section = np.full((SIDE, SIDE, SIDE), section, dtype=np.uint16)
            column[y >> 4] = section
        section[y & 15, z & 15, x & 15] = self.id_of(name)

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
