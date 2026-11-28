"""Behaviour cloning: predict the player's next inputs from what they could know."""

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as fn

from .actions import KEYS, PITCH_MAX, YAW_MAX, bin_centres, from_bin
from .dataset import MOTION, SPRINTING, Windows, archetypes, build_vocab, cache_for, load_session, windows
from .features import INPUTS
from .labels import ATTACK, BREAK, GO, USE, WARP
from .model import Config, Policy

WEIGHTS = {"keys": 1.0, "slot": 0.5, "yaw": 1.0, "pitch": 1.0}


@dataclass(frozen=True)
class Run:
    features: Path | tuple[Path, ...]  # one folder of extracted sessions, or several to learn from together
    out: Path
    steps: int = 2000
    batch: int = 16
    length: int = 128
    stride: int = 64
    lr: float = 3e-4
    change_weight: float = 4.0  # how much more a key going down or up counts than a key staying as it was
    keep_all: bool = False  # also write step-N.pt at every check, to choose between them by playing the sim
    free: bool = False  # no WARP command: the goal and where the walk is heading, the teleport is the policy's call
    # a vocabulary entry per shape of a block (each thickness of snow, a lower slab). Off: in the simulator the
    # policy mined 7.2 blocks with them and 7.8 without, the floor being split eight ways
    shaped: bool = False
    blind: bool = False  # hide the player's own motion, so "keep doing what I was doing" cannot be read off it
    # the share of training windows whose block, item and entity names are hidden (dataset.Windows): what makes
    # a policy carry out a command on a block or with an item it has no name for. Only with interface 2
    hide: float = 0.5
    # the share of training windows whose hotbar is in another order (dataset.Windows._dealt): what makes "the
    # slot of the command" any slot, where the recordings have the drill in one. Only with interface 2
    deal: float = 0.5
    # sessions whose BREAK ticks on these blocks are not learnt from: to ask afterwards whether the policy mines
    # a kind of block it has only ever walked past
    without: tuple[str, ...] = ()
    share: float = 1.0  # learn from this share of the training windows, the earliest: what less recording would give
    settle: int = 0  # ticks ahead a walk has to begin within, or the tick's goal is to stay: see `settle`
    # learn when the sprint key is down. Off: the game's toggle sprint holds it for the player who recorded
    # (down on 95% of their ticks) and `live.py` holds it for the policy, which is neither asked for the key nor
    # shown whether it is sprinting. Asked for it, it pressed it every tick against a toggle and turned it off
    # every other one
    sprint: bool = False
    cache: Path | None = None  # the sessions' large arrays are kept as files under here and read as needed
    eval_every: int = 0  # steps between held-out checks; the best one is the checkpoint kept
    overfit: int = 0  # train and test on this many windows: proves the wiring, nothing else
    device: str = "auto"
    threads: int = 4
    seed: int = 0


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def losses(logits: dict[str, torch.Tensor], batch: dict[str, torch.Tensor],
           change_weight: float = 1.0, skip: tuple[int, ...] = ()) -> dict[str, torch.Tensor]:  # fmt: skip
    mask, cam = batch["mask"], batch["cam_mask"]
    # a tick may count for more or less than another: play that turned out well, when learning from the policy's own
    worth = torch.ones_like(mask, dtype=torch.float)
    if "weight" in batch:
        worth = batch["weight"][:, :, None].expand(mask.shape)
    keys = fn.binary_cross_entropy_with_logits(logits["keys"], batch["keys"], reduction="none")
    # a held key is right most ticks just by staying held; the ticks that take skill are the changes
    before = torch.cat([batch["prev_keys"][:, :, None], batch["keys"][:, :, :-1]], 2)
    weight = (1.0 + (change_weight - 1.0) * (batch["keys"] != before))[mask] * worth[mask][:, None]
    weight[:, list(skip)] = 0.0  # keys that are not the policy's to press: nothing is learnt about them
    # the same for the hotbar: a switch is one tick in hundreds, and the tick that takes the teleport item out
    slot = fn.cross_entropy(logits["slot"][mask], batch["slot"][mask], reduction="none")
    held = torch.cat([batch["prev_slot"][:, :, None], batch["slot"][:, :, :-1]], 2)
    switch = (1.0 + (change_weight - 1.0) * (batch["slot"] != held))[mask] * worth[mask]
    return {
        "keys": (keys[mask] * weight).sum() / weight.sum(),
        "slot": (slot * switch).sum() / switch.sum(),
        "yaw": (fn.cross_entropy(logits["yaw"][cam], batch["yaw"][cam], reduction="none") * worth[cam]).sum()
        / worth[cam].sum().clamp(min=1e-6),
        "pitch": (fn.cross_entropy(logits["pitch"][cam], batch["pitch"][cam], reduction="none") * worth[cam]).sum()
        / worth[cam].sum().clamp(min=1e-6),
    }


TURN = 2.0  # degrees a tick; above this the player is turning, not holding aim


@torch.no_grad()
def evaluate(policy: Policy, data: Windows, device: torch.device, batch: int = 16,
             skip: tuple[int, ...] = ()) -> dict[str, float]:  # fmt: skip
    """How the first predicted action compares with the player's.

    Keys stay down for seconds, so "same as a moment ago" is right on most ticks and says little.
    The numbers that show skill are on the ticks where something changes: a key goes down or up,
    the slot switches, the camera turns.
    """
    policy.eval()
    cols: dict[str, list[np.ndarray]] = {}
    loss, batches = 0.0, 0
    for raw in torch.utils.data.DataLoader(data, batch_size=batch):
        item = {k: v.to(device) for k, v in raw.items()}
        logits, _ = policy(item)
        loss += sum(WEIGHTS[k] * v.item() for k, v in losses(logits, item, skip=skip).items())
        batches += 1
        mask, cam = item["mask"][:, :, 0].cpu().numpy(), item["cam_mask"][:, :, 0].cpu().numpy()
        first = {k: v[:, :, 0].float().cpu() for k, v in logits.items()}
        found = {
            "keys": (first["keys"] > 0).numpy()[mask], "keys_true": (raw["keys"][:, :, 0] > 0.5).numpy()[mask],
            "keys_before": (raw["prev_keys"] > 0.5).numpy()[mask],
            "slot": first["slot"].argmax(-1).numpy()[mask], "slot_true": raw["slot"][:, :, 0].numpy()[mask],
            "slot_before": raw["prev_slot"].numpy()[mask],
            "command": raw["goal_type"].numpy()[mask], "command_cam": raw["goal_type"].numpy()[cam],
        }  # fmt: skip
        for name, limit in (("yaw", YAW_MAX), ("pitch", PITCH_MAX)):
            centres = torch.from_numpy(bin_centres(limit)).float()
            found[name] = (torch.softmax(first[name], -1) @ centres).numpy()[cam]  # the expected turn
            found[f"{name}_true"] = from_bin(raw[name][:, :, 0].numpy(), limit)[cam]
        for key, value in found.items():
            cols.setdefault(key, []).append(value)
    policy.train()
    c = {key: np.concatenate(value) for key, value in cols.items()}
    learnt = [index for index in range(len(KEYS)) if index not in skip]
    c |= {key: c[key][:, learnt] for key in ("keys", "keys_true", "keys_before")}
    hit = (c["keys"] & c["keys_true"]).sum(0)
    f1 = 2 * hit / np.maximum(c["keys"].sum(0) + c["keys_true"].sum(0), 1)
    pressed = c["keys_true"].any(0)
    key_changed = c["keys_true"] != c["keys_before"]
    slot_changed = c["slot_true"] != c["slot_before"]
    turning = np.abs(c["yaw_true"]) > TURN
    tilting = np.abs(c["pitch_true"]) > TURN
    share = lambda ok, where: float(ok[where].mean()) if where.any() else 0.0  # noqa: E731
    by_command = {}
    # the same numbers per command: one can hide the other
    for name, code in (("go", GO), ("break", BREAK), ("warp", WARP), ("attack", ATTACK), ("use", USE)):
        ticks, cam_ticks = c["command"] == code, c["command_cam"] == code
        by_command |= {
            f"{name}_key_change_acc": share(c["keys"] == c["keys_true"], key_changed & ticks[:, None]),
            f"{name}_turn_direction_acc": share(np.sign(c["yaw"]) == np.sign(c["yaw_true"]), turning & cam_ticks),
            f"{name}_tilt_direction_acc": share(np.sign(c["pitch"]) == np.sign(c["pitch_true"]), tilting & cam_ticks),
            f"{name}_ticks": float(ticks.sum()),
        }
    return by_command | {
        "loss": loss / max(batches, 1),
        "key_f1": float(f1[pressed].mean()) if pressed.any() else 0.0,
        "key_change_acc": share(c["keys"] == c["keys_true"], key_changed),
        "slot_acc": float((c["slot"] == c["slot_true"]).mean()),
        "slot_change_acc": share(c["slot"] == c["slot_true"], slot_changed),
        "yaw_err_deg": float(np.abs(c["yaw"] - c["yaw_true"]).mean()),
        "yaw_err_if_still_deg": float(np.abs(c["yaw_true"]).mean()),
        "pitch_err_deg": float(np.abs(c["pitch"] - c["pitch_true"]).mean()),
        "turn_direction_acc": share(np.sign(c["yaw"]) == np.sign(c["yaw_true"]), turning),
        "turn_err_deg": share(np.abs(c["yaw"] - c["yaw_true"]), turning),
        "turn_err_if_still_deg": share(np.abs(c["yaw_true"]), turning),
        "tilt_direction_acc": share(np.sign(c["pitch"]) == np.sign(c["pitch_true"]), tilting),
        "ticks": float(len(c["slot"])), "key_changes": float(key_changed.sum()),
        "slot_changes": float(slot_changed.sum()), "turns": float(turning.sum()),
    }  # fmt: skip


MOVED = 0.4  # blocks: less than this over the ticks ahead and the player was not on their way anywhere yet


def settle(arrays: dict[str, np.ndarray], within: int) -> int:
    """GO ticks on which the player did not move for the next `within` ticks get the goal "stay here".

    The carrot looks two seconds ahead, so a player who looks around for a second and then walks has a goal
    six blocks off while standing still: on a third of the ticks with a goal over a block away no key to move
    is down. A policy that learns that stands about for a third of every walk it is sent on. With this the
    goal appears a moment before the player sets off, as it does when a plan gives it."""
    speed = np.linalg.norm(arrays["self"][:, [0, 2]].astype(np.float32), axis=1) / 4.0  # blocks a tick, level
    total = np.concatenate([[0.0], np.cumsum(speed)])
    rows = np.arange(len(speed))
    ahead = total[np.minimum(rows + within, len(speed) - 1) + 1] - total[rows + 1]
    waiting = (arrays["goal_type"] == GO) & (ahead < MOVED)
    stay = np.zeros(arrays["goal"].shape[1], dtype=arrays["goal"].dtype)
    stay[[0, 1, 7]] = 1.0  # a goal, at no distance, straight ahead
    arrays["goal"][waiting] = stay
    arrays["goal"][waiting, 8] = -arrays["self"][waiting, 3]  # level with the feet: the tilt left is the pitch
    return int(waiting.sum())


def suit(arrays: dict[str, np.ndarray], free: bool, general: bool, wait: int = 0, sprint: bool = True) -> None:
    """A loaded session as the kind of policy being trained is to see it."""
    if wait:
        settle(arrays, wait)
    if not sprint:  # not its key to press, so not its to see either: one player toggles sprint, another holds it
        arrays["self"][:, SPRINTING] = 0.0
    free_goal, free_type = arrays.pop("free_goal"), arrays.pop("free_type")
    if free:
        arrays["goal"], arrays["goal_type"] = free_goal, free_type
    else:
        arrays["far"] = np.zeros_like(arrays["far"])  # told what to do each tick, it is not told where to
    if not general:  # a policy of the first interface knows three commands: the others' ticks are not its to learn
        other = arrays["goal_type"] > WARP
        arrays["valid"] &= ~other
        arrays["goal_type"][other], arrays["goal"][other], arrays["aim"][other] = GO, 0.0, 0.0


def train(run: Run, config: Config = Config()) -> dict[str, float]:  # noqa: B008
    torch.manual_seed(run.seed)
    torch.set_num_threads(run.threads)
    device = pick_device(run.device)
    roots = run.features if isinstance(run.features, tuple) else (run.features,)
    folders = sorted(p.parent for root in roots for p in root.glob("*/features.npz"))
    if not folders:
        raise SystemExit(f"no extracted sessions under {run.features}; run `hka extract` first")
    vocab = build_vocab(folders, plain=not run.shaped)
    general = config.interface >= 2
    # the highest command it was trained on: playing gives no other
    vocab["commands"] = BREAK if run.free else (USE if general else WARP)
    vocab["free"] = run.free
    cache = cache_for(run.cache, vocab) if run.cache else None  # before anything else goes into the vocabulary
    vocab["settle"] = run.settle  # travels with the checkpoint: learning on from it has to label the same way
    vocab["sprint"] = "learnt" if run.sprint else "held"  # and playing has to hide what training hid
    skip = () if run.sprint else (KEYS.index("sprint"),)
    sessions = [load_session(folder, vocab, cache) for folder in folders]
    left_out = [index for index, name in enumerate(vocab["blocks"]) if name in run.without]
    for arrays in sessions:
        suit(arrays, run.free, general, run.settle, run.sprint)
        if left_out:
            arrays["valid"] &= ~((arrays["goal_type"] == BREAK) & np.isin(arrays["goal_kind"], left_out))
    if run.blind:
        vocab["blind"] = True  # travels with the checkpoint: playing has to hide the same things
        for arrays in sessions:
            arrays["self"][:, MOTION] = 0.0
    every = windows(sessions, run.length, run.stride)
    held_out = [w for w in every if w.validation]
    learn = [w for w in every if not w.validation]
    if run.overfit:
        learn = held_out = learn[: run.overfit]
    learn = learn[: max(int(len(learn) * run.share), 1)]
    anonymous = archetypes(vocab)
    train_set = Windows(sessions, learn, run.length, config.horizon, run.hide if general else 0.0, anonymous, run.seed,
                        run.deal if general else 0.0)  # fmt: skip
    val_set = Windows(sessions, held_out, run.length, config.horizon)
    nameless = Windows(sessions, held_out, run.length, config.horizon, 1.0, anonymous)  # the same, every name hidden
    print(f"{len(folders)} sessions, {len(learn)} training windows, {len(held_out)} held out, on {device}")

    policy = Policy(config).to(device)
    with torch.no_grad():  # the lazy layer takes its size from a first batch
        policy({k: v[None].to(device) for k, v in train_set[0].items() if k in INPUTS})
    optimiser = torch.optim.AdamW(policy.parameters(), lr=run.lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, run.lr, total_steps=run.steps, pct_start=0.05)
    rng = torch.Generator().manual_seed(run.seed)
    loader = torch.utils.data.DataLoader(train_set, batch_size=run.batch, shuffle=True, generator=rng)

    run.out.mkdir(parents=True, exist_ok=True)
    def check(step: int, best: float) -> tuple[dict[str, float], float]:
        result = evaluate(policy, val_set, device, run.batch, skip)
        if not run.overfit:  # how much of that is left when no block, item or entity has a name
            hidden = evaluate(policy, nameless, device, run.batch, skip)
            shown = ("loss", "key_change_acc", "turn_direction_acc", "slot_change_acc", "break_key_change_acc")
            result |= {f"nameless_{key}": hidden[key] for key in shown}
        print(f"step {step:5d}  held out: " + "  ".join(f"{k} {v:.3f}" for k, v in result.items()), flush=True)
        saved = {"model": policy.state_dict(), "config": config.to_dict(), "vocab": vocab,
                 "metrics": result, "steps": step}  # fmt: skip
        if run.keep_all:
            torch.save(saved, run.out / f"step-{step}.pt")
        if result["loss"] < best:  # weights are only kept from the step that did best on unseen minutes
            torch.save(saved, run.out / "policy.pt")
            (run.out / "metrics.json").write_text(json.dumps(result | {"step": step}, indent=2))
        return result, min(best, result["loss"])

    step, started, result, best = 0, time.time(), {}, float("inf")
    while step < run.steps:
        for raw in loader:
            item = {k: v.to(device) for k, v in raw.items()}
            parts = losses(policy(item)[0], item, run.change_weight, skip)
            loss = sum(WEIGHTS[k] * v for k, v in parts.items())
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimiser.step()
            schedule.step()
            step += 1
            if step % 50 == 0 or step == run.steps:
                shown = " ".join(f"{k} {v.item():.3f}" for k, v in parts.items())
                print(f"step {step:5d}  loss {loss.item():.3f}  {shown}  {time.time() - started:.0f}s", flush=True)
            if step == run.steps or (run.eval_every and step % run.eval_every == 0):
                result, best = check(step, best)
            if step == run.steps:
                break
    return result
