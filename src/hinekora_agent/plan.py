"""Where a walker can stand around the player, and the shortest way between two such places.

Blocks are whole cubes here: anything that is not air is solid. Moves are one block north, south,
east or west, staying level, stepping up one (a jump) or dropping up to three.
"""

import numpy as np

DROP = 3
MOVES = ((0, 1), (0, -1), (1, 0), (-1, 0))  # (dz, dx)


class Ground:
    """A cube of the world [y][z][x] as a walker sees it. Cells are (y, z, x) of the block the feet are in."""

    def __init__(self, cube: np.ndarray, air: np.ndarray) -> None:
        self.open = air[cube]
        stand = np.zeros_like(self.open)
        stand[1:-1] = ~self.open[:-2] & self.open[1:-1] & self.open[2:]
        stand[:, [0, -1]] = stand[:, :, [0, -1]] = False  # nothing on the rim: its neighbours are unknown
        stand[[0, -1]] = False
        self.stand = stand
        side = len(cube)
        above = np.zeros((DROP + 2, side, side, side), dtype=bool)  # above[k]: the k cells over the head are air
        above[0] = True
        for k in range(1, DROP + 2):
            above[k, : side - k - 1] = above[k - 1, : side - k - 1] & self.open[k + 1 :]
        self.above = above
        self._flooded: tuple | None = None
        self._steps = stand

    def _step(self, frontier: np.ndarray, box: tuple[slice, slice, slice] = (slice(None),) * 3) -> np.ndarray:
        """Every cell one move away from a cell in `frontier`, which is the part `box` of the cube."""
        stand, above = self.stand[box], self.above[(slice(None), *box)]
        out = np.zeros_like(frontier)
        jump = frontier & above[1]
        for dz, dx in MOVES:
            moved = np.roll(frontier, (dz, dx), (1, 2))
            out |= moved
            out[1:] |= np.roll(jump, (dz, dx), (1, 2))[:-1]
            for k in range(1, DROP + 1):  # a drop of k: the column it falls through is open
                out[:-k] |= moved[k:] & above[k][:-k]
        return out & stand

    def _flood(self, start: tuple[int, int, int], limit: int) -> np.ndarray:
        """Moves from `start` to every cell within `limit` moves, -1 where there is no way. Kept for the
        next call: finding a way to each of several blocks is then one flood, not one each.

        Each step is worked out only in the box the last one reached, grown by what one move can cover: a
        step over the whole cube every time was most of the 50 ms a tick that plans took."""
        if self._flooded != (start, limit):
            side = len(self.stand)
            steps = np.full(self.stand.shape, -1, dtype=np.int32)
            steps[start] = 0
            low, high = np.array(start), np.array(start) + 1  # the cells reached last are in [low, high)
            frontier = np.ones((1, 1, 1), dtype=bool)
            for count in range(1, limit + 1):
                grown_low = np.maximum(low - (DROP, 1, 1), 0)  # a move goes one to the side, one up, DROP down
                grown_high = np.minimum(high + 1, side)
                wider = np.zeros(tuple(grown_high - grown_low), dtype=bool)
                at = tuple(slice(a, b) for a, b in zip(low - grown_low, high - grown_low, strict=True))
                wider[at] = frontier
                box = tuple(slice(a, b) for a, b in zip(grown_low, grown_high, strict=True))
                reached = self._step(wider, box) & (steps[box] < 0)
                if not reached.any():
                    break
                steps[box][reached] = count
                cells = np.argwhere(reached)
                low, high = grown_low + cells.min(0), grown_low + cells.max(0) + 1
                frontier = reached[tuple(slice(a, b) for a, b in zip(cells.min(0), cells.max(0) + 1, strict=True))]
            self._flooded, self._steps = (start, limit), steps
        return self._steps

    def steps(self, start: tuple[int, int, int], limit: int = 96) -> np.ndarray:
        """Moves from `start` to every cell, -1 where there is no way within `limit`. Nothing if `start` is no
        place to stand."""
        if not self.stand[start]:
            return np.full(self.stand.shape, -1, dtype=np.int32)
        return self._flood(start, limit)

    def reached(self, start: tuple[int, int, int], limit: int = 96) -> np.ndarray:
        """Every cell [n, 3] there is a way to from `start`, itself included."""
        return np.argwhere(self._flood(start, limit) >= 0)

    def path(self, start: tuple[int, int, int], goals: np.ndarray, limit: int = 96) -> list[tuple[int, int, int]]:
        """Cells from `start` to the nearest True cell of `goals`, both ends included; empty if there is no way."""
        if not self.stand[start]:
            return []
        steps = self._flood(start, limit)
        reached = np.argwhere(goals & (steps >= 0))
        if not len(reached):
            return []
        cell = tuple(int(v) for v in reached[np.argmin(steps[tuple(reached.T)])])
        count = int(steps[cell])
        way = [cell]
        while count:
            count -= 1
            cell = self._before(cell, steps, count)
            way.append(cell)
        return way[::-1]

    def _before(self, cell: tuple[int, int, int], steps: np.ndarray, count: int) -> tuple[int, int, int]:
        """A cell `count` steps from the start that `cell` is one move from."""
        y, z, x = cell
        for dz, dx in MOVES:
            for dy in range(-1, DROP + 1):  # the earlier cell is dy above this one
                before = (y + dy, z - dz, x - dx)
                if steps[before] != count:
                    continue
                if dy == 0 or (dy == -1 and self.above[1][before]) or (dy > 0 and self.above[dy][cell]):
                    return before
        raise AssertionError("a reached cell has no cell before it")


def carrot(way: list[np.ndarray], pos: np.ndarray, progress: int, ahead: float, clear=None) -> tuple[int, np.ndarray]:
    """How far along `way` the walker is, and the point further on to head for: the first one `ahead`
    blocks from them, or with `clear(point)` given, the last one before that which it holds for. A walker
    heads straight for the point, so one behind a corner walks them into the corner."""
    reach = min(progress + 12, len(way))
    progress += int(np.argmin([np.linalg.norm(point - pos) for point in way[progress:reach]]))
    best = way[min(progress + 1, len(way) - 1)]  # the next step, if nothing further on will do
    for point in way[progress + 1 :]:
        far = np.linalg.norm(point - pos) >= ahead
        if clear is None or clear(point):
            best = point
        if far:
            return progress, point if clear is None else best
    return progress, way[-1] if clear is None else best
