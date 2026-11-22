"""Extracted sessions -> training windows on a shared vocabulary."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .actions import PITCH_MAX, YAW_MAX, to_bin
from .features import OBSERVATION
from .world import AIR, bare

BLOCK_VOCAB = 256  # 0 air, 1 any block outside the vocabulary
ITEM_VOCAB = 64  # 0 empty, 1 any item outside the vocabulary
BLOCK_KEYS = ("grid", "ray_kind", "goal_kind", "look_kind")
MINUTE = 1200  # ticks; whole minutes go to training or to validation, never split
VAL_EVERY = 7
# in "self": velocity and the sprinting and sneaking flags, which give away what was pressed a tick ago
MOTION = [0, 1, 2, 7, 8]


def build_vocab(feature_dirs: list[Path], plain: bool = False) -> dict[str, list[str]]:
    """The most common blocks and items over all sessions, in a fixed order."""
    blocks: dict[str, int] = {}
    items: dict[str, int] = {}
    for folder in feature_dirs:
        names = json.loads((folder / "names.json").read_text())
        for index, count in names["block_counts"].items():
            name = names["blocks"][int(index)]
            name = bare(name) if plain else name  # plain: a block is its id, whatever its shape
            blocks[name] = blocks.get(name, 0) + count
        for item in names["items"]:
            items[item] = items.get(item, 0) + 1
    for name in AIR:
        blocks.pop(name, None)
    items.pop("", None)
    ranked = sorted(blocks, key=lambda n: (-blocks[n], n))[: BLOCK_VOCAB - 2]
    return {"blocks": ["minecraft:air", "?", *ranked], "items": ["", "?", *sorted(items)[: ITEM_VOCAB - 2]]}


def _lookup(local: list[str], shared: list[str]) -> np.ndarray:
    index = {name: i for i, name in enumerate(shared)} | dict.fromkeys(AIR, 0)
    # a vocabulary from before block shapes were kept knows the plain id only
    return np.array([index.get(name, index.get(bare(name), 1)) for name in local], dtype=np.int64)


def load_session(folder: Path, vocab: dict[str, list[str]]) -> dict[str, np.ndarray]:
    names = json.loads((folder / "names.json").read_text())
    blocks = _lookup(names["blocks"], vocab["blocks"])
    items = _lookup(names["items"], vocab["items"])
    with np.load(folder / "features.npz") as data:
        arrays = {key: data[key] for key in data.files}
    for key in BLOCK_KEYS:
        arrays[key] = blocks[arrays[key]].astype(np.uint8)
    arrays["hotbar"] = items[arrays["hotbar"]].astype(np.uint8)
    arrays["act_yaw_bin"] = to_bin(arrays.pop("act_yaw"), YAW_MAX)
    arrays["act_pitch_bin"] = to_bin(arrays.pop("act_pitch"), PITCH_MAX)
    return arrays


@dataclass(frozen=True)
class Window:
    session: int
    start: int
    stop: int  # exclusive; also where targets stop being read
    validation: bool


def windows(sessions: list[dict[str, np.ndarray]], length: int, stride: int) -> list[Window]:
    """Runs inside one episode and one minute, cut into windows; every seventh minute is validation."""
    out: list[Window] = []
    for number, arrays in enumerate(sessions):
        episode = arrays["episode"]
        minute = np.arange(len(episode)) // MINUTE
        edges = np.flatnonzero((np.diff(episode) != 0) | (np.diff(minute) != 0)) + 1
        for low, high in zip([0, *edges], [*edges, len(episode)], strict=True):
            if arrays["valid"][low:high].sum() < 20:
                continue
            validation = int(minute[low]) % VAL_EVERY == VAL_EVERY - 1
            last = max(high - length, low)
            for start in sorted({*range(low, last + 1, stride), last}):  # the last one reaches the end
                out.append(Window(number, start, min(start + length, high), validation))
    return out


class Windows(torch.utils.data.Dataset):
    """Each item is `length` rows (zero padded) with the `horizon` next actions as targets per row."""

    def __init__(self, sessions, chosen: list[Window], length: int, horizon: int) -> None:
        self.sessions, self.chosen, self.length, self.horizon = sessions, chosen, length, horizon

    def __len__(self) -> int:
        return len(self.chosen)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        window = self.chosen[index]
        arrays = self.sessions[window.session]
        rows = np.arange(window.start, window.stop)
        pad = self.length - len(rows)
        ahead = rows[:, None] + np.arange(self.horizon)[None, :]
        reachable = ahead < window.stop
        ahead = np.minimum(ahead, window.stop - 1)
        item = {key: arrays[key][rows] for key in OBSERVATION}
        item["keys"] = arrays["act_keys"][ahead].astype(np.float32)
        item["slot"] = arrays["act_slot"][ahead].astype(np.int64)
        item["yaw"] = arrays["act_yaw_bin"][ahead]
        item["pitch"] = arrays["act_pitch_bin"][ahead]
        before = np.maximum(rows - 1, window.start)  # the input the state was left with
        item["prev_keys"] = arrays["act_keys"][before].astype(np.float32)
        item["prev_slot"] = arrays["act_slot"][before].astype(np.int64)
        item["mask"] = reachable & arrays["valid"][ahead]
        item["cam_mask"] = item["mask"] & arrays["cam_valid"][ahead]
        if "weight" in arrays:
            item["weight"] = arrays["weight"][rows]
        return {key: torch.from_numpy(_pad(value, pad)) for key, value in item.items()}


def _pad(value: np.ndarray, pad: int) -> np.ndarray:
    if value.dtype == np.uint16:
        value = value.astype(np.int64)
    if not pad:
        return value
    return np.concatenate([value, np.zeros((pad, *value.shape[1:]), dtype=value.dtype)])
