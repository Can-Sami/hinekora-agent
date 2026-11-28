"""Extracted sessions -> training windows on a shared vocabulary."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .actions import PITCH_MAX, YAW_MAX, to_bin
from .features import OBSERVATION
from .world import AIR, ARCHETYPES, archetype, bare

BLOCK_VOCAB = 256  # 0 air, 1 any block outside the vocabulary, then the archetypes, then the commonest blocks
ITEM_VOCAB = 64  # 0 empty, 1 any item outside the vocabulary
ENT_VOCAB = 32  # 0 none, 1 any kind of entity outside the vocabulary
BLOCK_KEYS = ("grid", "ray_kind", "goal_kind", "look_kind")
HALVED = ("boi", "ents", "ray_dist")  # the large float arrays: kept at half precision, made whole again per window
MAPPED = ("grid", "ray_kind", "ray_dist", "boi", "ents")  # what a cache keeps on disk: nine tenths of a session
SLOTS = 9
HELD = slice(13, 22)  # in "self": which slot is in hand, one of nine
MINUTE = 1200  # ticks; whole minutes go to training or to validation, never split
VAL_EVERY = 7
# in "self": velocity and the sprinting and sneaking flags, which give away what was pressed a tick ago
MOTION = [0, 1, 2, 7, 8]
SPRINTING = 7  # in "self": the sprinting flag alone


def build_vocab(feature_dirs: list[Path], plain: bool = False) -> dict[str, list[str]]:
    """The most common blocks, items and kinds of entity over all sessions, in a fixed order."""
    blocks: dict[str, int] = {}
    items: dict[str, int] = {}
    ents: dict[str, int] = {}
    for folder in feature_dirs:
        names = json.loads((folder / "names.json").read_text())
        for index, count in names["block_counts"].items():
            name = names["blocks"][int(index)]
            name = bare(name) if plain else name  # plain: a block is its id, whatever its shape
            blocks[name] = blocks.get(name, 0) + count
        for item in names["items"]:
            items[item] = items.get(item, 0) + 1
        for kind in names.get("ents", ()):
            ents[kind] = ents.get(kind, 0) + 1
    for name in AIR:
        blocks.pop(name, None)
    items.pop("", None)
    ents.pop("", None)
    ranked = sorted(blocks, key=lambda n: (-blocks[n], n))[: BLOCK_VOCAB - 2 - len(ARCHETYPES)]
    common = sorted(ents, key=lambda n: (-ents[n], n))[: ENT_VOCAB - 2]
    return {"blocks": ["minecraft:air", "?", *ARCHETYPES, *ranked],
            "items": ["", "?", *sorted(items)[: ITEM_VOCAB - 2]], "ents": ["", "?", *common]}  # fmt: skip


def _lookup(local: list[str], shared: list[str], blocks: bool = False) -> np.ndarray:
    """Local ids -> shared ones. A block the vocabulary does not have is its archetype (a slab, a pane,
    something solid) if the vocabulary has those, so a place never seen is still a place that can be walked."""
    index = {name: i for i, name in enumerate(shared)} | dict.fromkeys(AIR, 0)
    if not blocks:
        return np.array([index.get(name, 1) for name in local], dtype=np.int64)
    # a vocabulary from before block shapes were kept knows the plain id only
    return np.array([index.get(name, index.get(bare(name), index.get(archetype(name), 1))) for name in local],
                    dtype=np.int64)  # fmt: skip


def archetypes(vocab: dict[str, list[str]]) -> np.ndarray:
    """Per block of the vocabulary, the entry that stands for its archetype: what it becomes with its name hidden."""
    index = {name: i for i, name in enumerate(vocab["blocks"])}
    return np.array([0 if name in AIR else index.get(archetype(name), 1) for name in vocab["blocks"]], dtype=np.uint8)


def cache_for(root: Path, vocab: dict[str, list[str]]) -> Path:
    """Where sessions loaded with this vocabulary keep their large arrays on disk, see `load_session`."""
    key = hashlib.sha1(json.dumps([vocab["blocks"], vocab["items"], vocab.get("ents")]).encode()).hexdigest()[:12]
    folder = root / key
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def load_session(folder: Path, vocab: dict[str, list[str]], cache: Path | None = None) -> dict[str, np.ndarray]:
    """One extracted session on the shared vocabulary. With `cache`, the large arrays are files there, read as
    they are needed: ten hours of play are 3 GB of them, which a 16 GB machine cannot also hold twice."""
    stamp = int((folder / "features.npz").stat().st_mtime)
    kept = {key: cache / f"{folder.name}.{stamp}.{key}.npy" for key in MAPPED} if cache else {}
    if kept and all(path.exists() for path in kept.values()):
        with np.load(folder / "features.npz") as data:
            arrays = {key: data[key] for key in data.files if key not in MAPPED}
        arrays |= {key: np.load(path, mmap_mode="r") for key, path in kept.items()}
        return _shared(folder, arrays, vocab, done=MAPPED)
    with np.load(folder / "features.npz") as data:
        arrays = _shared(folder, {key: data[key] for key in data.files}, vocab)
    for key, path in kept.items():
        np.save(path.with_suffix(".tmp.npy"), arrays[key])
        path.with_suffix(".tmp.npy").replace(path)  # whole or not there: another run may be reading
        arrays[key] = np.load(path, mmap_mode="r")
    return arrays


def _shared(folder: Path, arrays: dict[str, np.ndarray], vocab: dict[str, list[str]], done=()) -> dict:
    """Session ids -> the vocabulary's, and the smaller types; `done` were stored that way already."""
    names = json.loads((folder / "names.json").read_text())
    blocks = _lookup(names["blocks"], vocab["blocks"], blocks=True)
    items = _lookup(names["items"], vocab["items"])
    for key in BLOCK_KEYS:
        if key not in done:
            arrays[key] = blocks[arrays[key]].astype(np.uint8)
    arrays["hotbar"] = items[arrays["hotbar"]].astype(np.uint8)
    ents = _lookup(names.get("ents", [""]), vocab.get("ents", ["", "?"]))
    arrays["ent_kind"] = ents[arrays["ent_kind"]].astype(np.uint8)
    for key in HALVED:  # ten hours of play have to fit beside everything else in 16 GB
        if key not in done:
            arrays[key] = arrays[key].astype(np.float16)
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


def mark_goal(item: dict[str, np.ndarray]) -> None:
    """Adds which cells of the grid and which sight lines hold a block of the goal's kind. Read off the ids
    while they still say what each block is, so the marks stay true once the names are hidden."""
    kind = np.asarray(item["goal_kind"])
    known = kind > 0
    item["grid_goal"] = (item["grid"] == kind[..., None, None, None]) & known[..., None, None, None]
    item["ray_goal"] = (item["ray_kind"] == kind[..., None]) & known[..., None]


class Windows(torch.utils.data.Dataset):
    """Each item is `length` rows (zero padded) with the `horizon` next actions as targets per row.

    `hide` is the share of windows whose names are taken away: every block (or, half the time, a random half
    of them) becomes its archetype, and as often again every item and every kind of entity becomes "?". What
    is left says what the policy needs to carry out a command: what is solid, which blocks are the goal's,
    which slot to hold. A policy that has learnt to play by that plays where the names are new. `hide=1`
    hides everything in every window, to measure exactly that."""

    def __init__(self, sessions, chosen: list[Window], length: int, horizon: int, hide: float = 0.0,
                 anonymous: np.ndarray | None = None, seed: int = 0, shuffle: float = 0.0) -> None:  # fmt: skip
        self.sessions, self.chosen, self.length, self.horizon = sessions, chosen, length, horizon
        self.hide, self.anonymous = hide, anonymous
        # the share of windows whose hotbar is dealt out again, see `_dealt`
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.chosen)

    def _hidden(self, item: dict[str, np.ndarray]) -> None:
        rng, everything = self.rng, self.hide >= 1.0
        if everything or rng.random() < 0.67:
            table = self.anonymous
            if not everything and rng.random() < 0.5:
                table = np.where(rng.random(len(table)) < 0.5, table, np.arange(len(table), dtype=table.dtype))
            for key in BLOCK_KEYS:
                item[key] = table[item[key]]
        if everything or rng.random() < 0.67:
            item["hotbar"] = np.minimum(item["hotbar"], 1)
        if everything or rng.random() < 0.67:
            item["ent_kind"] = np.minimum(item["ent_kind"], 1)

    def _dealt(self, item: dict[str, np.ndarray]) -> None:
        """The same window with the hotbar in another order: every slot it shows, asks for and takes moves
        with its item. The player keeps the drill in one slot for ten hours, so "the slot of the command"
        would otherwise be learnt as that one slot; with this a tool is used from wherever it is."""
        to = self.rng.permutation(SLOTS)  # the item in slot i is now in slot to[i]
        back = np.argsort(to)
        item["hotbar"] = item["hotbar"][:, back]
        own = item["self"].copy()
        own[:, HELD] = item["self"][:, HELD][:, back]
        item["self"] = own
        asked = item["goal_slot"].astype(np.int64)
        item["goal_slot"] = np.where(asked > 0, to[np.maximum(asked, 1) - 1] + 1, 0).astype(item["goal_slot"].dtype)
        for key in ("slot", "prev_slot"):
            item[key] = to[item[key]]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        window = self.chosen[index]
        arrays = self.sessions[window.session]
        rows = np.arange(window.start, window.stop)
        pad = self.length - len(rows)
        ahead = rows[:, None] + np.arange(self.horizon)[None, :]
        reachable = ahead < window.stop
        ahead = np.minimum(ahead, window.stop - 1)
        item = {key: arrays[key][rows] for key in OBSERVATION}
        mark_goal(item)
        if self.anonymous is not None and (self.hide >= 1.0 or self.rng.random() < self.hide):
            self._hidden(item)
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
        if self.shuffle and self.rng.random() < self.shuffle:
            self._dealt(item)
        return {key: torch.from_numpy(_pad(value, pad)) for key, value in item.items()}


def _pad(value: np.ndarray, pad: int) -> np.ndarray:
    if value.dtype == np.uint16:
        value = value.astype(np.int64)
    elif value.dtype == np.float16:
        value = value.astype(np.float32)
    if not pad:
        return value
    return np.concatenate([value, np.zeros((pad, *value.shape[1:]), dtype=value.dtype)])
