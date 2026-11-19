"""A tiny recorded session: a stone floor, one ore block ahead, and a player who mines it."""

import base64
import gzip
import json
from pathlib import Path

import pytest

ORE = (0, 65, 3)


def _chunk() -> dict:
    # section y=4 (blocks 64..79): stone at y=64, the ore at ORE, air elsewhere
    cells = bytearray(4096)
    for i in range(256):
        cells[i] = 1
    cells[(ORE[1] - 64) * 256 + ORE[2] * 16 + ORE[0]] = 2
    palette = ["minecraft:air", "minecraft:stone", "minecraft:infested_cobblestone[lit=false]"]
    section = {"y": 4, "pal": palette, "w": 1, "idx": base64.b64encode(bytes(cells)).decode()}
    return {"k": "chunk", "x": 0, "z": 0, "s": [section, {"y": 3, "pal": ["minecraft:stone"]}]}


def _tick(t: int, **more) -> dict:
    base = {"t": t, "p": [0.5, 65.0, 0.5], "v": [0, 0, 0], "r": [0.0, 0.0], "og": True, "slot": 0,
            "km": [], "ev": []}  # fmt: skip
    return base | more


@pytest.fixture
def session(tmp_path: Path) -> Path:
    folder = tmp_path / "20260101-000000-000"
    folder.mkdir()
    (folder / "meta.json").write_text(json.dumps({"schema": 2, "sampling": {"entityRadius": 24.0}}))
    look = {"b": list(ORE), "id": "minecraft:infested_cobblestone", "f": "north", "d": 2.0}
    drill = {"sb": "TITANIUM_DRILL_4", "name": "Drill"}
    ticks = [_tick(0, ev=[_chunk(), {"k": "hotbar", "v": [drill] + [None] * 8}])]
    ticks += [_tick(t, r=[t * 1.5, 0.0]) for t in range(1, 5)]  # turning: 1.5 degrees a tick
    ticks += [_tick(t, r=[6.0, 0.0], km=["attack"], look=look, dig={"b": list(ORE), "p": 0.0}) for t in range(5, 30)]
    ticks += [_tick(30, r=[6.0, 0.0], km=["attack"], ev=[{"k": "blk", "b": list(ORE), "id": "minecraft:bedrock"}])]
    ticks += [_tick(t, r=[6.0, 0.0]) for t in range(31, 60)]
    with gzip.open(folder / "ticks-0000.jsonl.gz", "wt") as out:
        for tick in ticks:
            out.write(json.dumps(tick) + "\n")
    return folder
