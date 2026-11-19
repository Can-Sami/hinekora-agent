import torch

from hinekora_agent import features
from hinekora_agent.dataset import Windows, build_vocab, load_session, windows
from hinekora_agent.model import Config, Policy
from hinekora_agent.train import Run, losses, train


def _extracted(session, tmp_path):
    features.extract(session, tmp_path / "features" / session.name)
    return tmp_path / "features"


def test_windows_carry_future_actions_and_mask_what_is_past_the_end(session, tmp_path):
    folder = _extracted(session, tmp_path) / session.name
    vocab = build_vocab([folder])
    assert vocab["blocks"][:2] == ["minecraft:air", "?"] and "TITANIUM_DRILL_4" in vocab["items"]
    data = [load_session(folder, vocab)]
    chosen = windows(data, length=32, stride=16)
    item = Windows(data, chosen, length=32, horizon=8)[0]
    assert item["grid"].shape == (32, 11, 15, 15) and item["keys"].shape == (32, 8, 9)
    assert item["keys"][0, 4, 7] == 1.0 and item["keys"][0, 3, 7] == 0.0  # attack starts 4 ticks ahead
    assert item["mask"][0].all() and not item["mask"][31, 1:].any()


def test_policy_shapes_and_loss(session, tmp_path):
    folder = _extracted(session, tmp_path) / session.name
    data = [load_session(folder, build_vocab([folder]))]
    item = Windows(data, windows(data, 32, 16), 32, 8)[0]
    batch = {k: v[None] for k, v in item.items()}
    logits, memory = Policy(Config(hidden=32))(batch)
    assert logits["keys"].shape == (1, 32, 8, 9) and logits["yaw"].shape == (1, 32, 8, 21)
    assert memory.shape == (2, 1, 32)
    assert all(torch.isfinite(v) for v in losses(logits, batch).values())


def test_training_learns_the_tiny_session(session, tmp_path):
    result = train(Run(_extracted(session, tmp_path), tmp_path / "run", steps=150, batch=2, length=32,
                       stride=16, overfit=4, lr=3e-3, threads=2), Config(hidden=48, dropout=0.0))  # fmt: skip
    assert result["key_f1"] > 0.9 and result["yaw_err_deg"] < 0.5
    assert result["key_changes"] >= 2 and result["key_change_acc"] > 0.6
    assert (tmp_path / "run" / "policy.pt").exists()
