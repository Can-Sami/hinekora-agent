"""Behaviour cloning: predict the player's next inputs from what they could know."""

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as fn

from .actions import PITCH_MAX, YAW_MAX, from_bin
from .dataset import Windows, build_vocab, load_session, windows
from .features import OBSERVATION
from .model import Config, Policy

WEIGHTS = {"keys": 1.0, "slot": 0.5, "yaw": 1.0, "pitch": 1.0}


@dataclass(frozen=True)
class Run:
    features: Path
    out: Path
    steps: int = 2000
    batch: int = 16
    length: int = 128
    stride: int = 64
    lr: float = 3e-4
    goal_dropout: float = 0.3  # share of sequences trained with the goal's position hidden
    overfit: int = 0  # train and test on this many windows: proves the wiring, nothing else
    device: str = "auto"
    threads: int = 4
    seed: int = 0


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def losses(logits: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    mask, cam = batch["mask"], batch["cam_mask"]
    keys = fn.binary_cross_entropy_with_logits(logits["keys"], batch["keys"], reduction="none").mean(-1)
    return {
        "keys": keys[mask].mean(),
        "slot": fn.cross_entropy(logits["slot"][mask], batch["slot"][mask]),
        "yaw": fn.cross_entropy(logits["yaw"][cam], batch["yaw"][cam]),
        "pitch": fn.cross_entropy(logits["pitch"][cam], batch["pitch"][cam]),
    }


def hide_goal_position(batch: dict[str, torch.Tensor], share: float, rng: torch.Generator) -> None:
    """For some sequences only the goal's kind is left, so the policy also learns to find one."""
    hidden = torch.rand(batch["goal"].shape[0], generator=rng) < share
    batch["goal"][hidden, :, 1:] = 0.0


@torch.no_grad()
def evaluate(policy: Policy, data: Windows, device: torch.device, batch: int = 16) -> dict[str, float]:
    """How well the first predicted action matches the player's, beside doing nothing."""
    policy.eval()
    total = {"n": 0.0, "cam_n": 0.0, "loss": 0.0, "batches": 0.0, "yaw_err": 0.0, "pitch_err": 0.0,
             "yaw_idle": 0.0, "slot_ok": 0.0}  # fmt: skip
    hit = np.zeros((3, 9))  # true positive, predicted, actual; per key
    for raw in torch.utils.data.DataLoader(data, batch_size=batch):
        item = {k: v.to(device) for k, v in raw.items()}
        logits, _ = policy(item)
        total["loss"] += sum(WEIGHTS[k] * v.item() for k, v in losses(logits, item).items())
        total["batches"] += 1
        mask, cam = item["mask"][:, :, 0], item["cam_mask"][:, :, 0]
        said = logits["keys"][:, :, 0][mask] > 0
        truth = item["keys"][:, :, 0][mask] > 0.5
        hit += np.stack([(said & truth).sum(0).cpu(), said.sum(0).cpu(), truth.sum(0).cpu()])
        total["slot_ok"] += (logits["slot"][:, :, 0].argmax(-1) == item["slot"][:, :, 0])[mask].sum().item()
        total["n"] += mask.sum().item()
        total["cam_n"] += cam.sum().item()
        for name, limit in (("yaw", YAW_MAX), ("pitch", PITCH_MAX)):
            said_deg = from_bin(logits[name][:, :, 0].argmax(-1)[cam].cpu().numpy(), limit)
            true_deg = from_bin(item[name][:, :, 0][cam].cpu().numpy(), limit)
            total[f"{name}_err"] += float(np.abs(said_deg - true_deg).sum())
            if name == "yaw":
                total["yaw_idle"] += float(np.abs(true_deg).sum())
    policy.train()
    f1 = 2 * hit[0] / np.maximum(hit[1] + hit[2], 1)
    n, cam_n = max(total["n"], 1), max(total["cam_n"], 1)
    return {
        "loss": total["loss"] / max(total["batches"], 1),
        "key_f1": float(f1[hit[2] > 0].mean()) if (hit[2] > 0).any() else 0.0,
        "slot_acc": total["slot_ok"] / n,
        "yaw_err_deg": total["yaw_err"] / cam_n,
        "yaw_err_if_still_deg": total["yaw_idle"] / cam_n,
        "pitch_err_deg": total["pitch_err"] / cam_n,
        "ticks": n,
    }


def train(run: Run, config: Config = Config()) -> dict[str, float]:  # noqa: B008
    torch.manual_seed(run.seed)
    torch.set_num_threads(run.threads)
    device = pick_device(run.device)
    folders = sorted(p.parent for p in run.features.glob("*/features.npz"))
    if not folders:
        raise SystemExit(f"no extracted sessions under {run.features}; run `hka extract` first")
    vocab = build_vocab(folders)
    sessions = [load_session(folder, vocab) for folder in folders]
    every = windows(sessions, run.length, run.stride)
    held_out = [w for w in every if w.validation]
    learn = [w for w in every if not w.validation]
    if run.overfit:
        learn = held_out = learn[: run.overfit]
    train_set = Windows(sessions, learn, run.length, config.horizon)
    val_set = Windows(sessions, held_out, run.length, config.horizon)
    print(f"{len(folders)} sessions, {len(learn)} training windows, {len(held_out)} held out, on {device}")

    policy = Policy(config).to(device)
    with torch.no_grad():  # the lazy layer takes its size from a first batch
        policy({k: v[None].to(device) for k, v in train_set[0].items() if k in OBSERVATION})
    optimiser = torch.optim.AdamW(policy.parameters(), lr=run.lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, run.lr, total_steps=run.steps, pct_start=0.05)
    rng = torch.Generator().manual_seed(run.seed)
    loader = torch.utils.data.DataLoader(train_set, batch_size=run.batch, shuffle=True, generator=rng)

    run.out.mkdir(parents=True, exist_ok=True)
    step, started, result = 0, time.time(), {}
    while step < run.steps:
        for raw in loader:
            hide_goal_position(raw, 0.0 if run.overfit else run.goal_dropout, rng)
            item = {k: v.to(device) for k, v in raw.items()}
            parts = losses(policy(item)[0], item)
            loss = sum(WEIGHTS[k] * v for k, v in parts.items())
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimiser.step()
            schedule.step()
            step += 1
            if step % 25 == 0 or step == run.steps:
                shown = " ".join(f"{k} {v.item():.3f}" for k, v in parts.items())
                print(f"step {step:5d}  loss {loss.item():.3f}  {shown}  {time.time() - started:.0f}s", flush=True)
            if step == run.steps:
                break
    result = evaluate(policy, val_set, device, run.batch)
    torch.save({"model": policy.state_dict(), "config": config.to_dict(), "vocab": vocab,
                "metrics": result, "steps": step}, run.out / "policy.pt")  # fmt: skip
    (run.out / "metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result
