import copy

import numpy as np

from hinekora_agent import rl
from hinekora_agent.features import Extractor
from hinekora_agent.live import Decode, load_policy
from hinekora_agent.session import read_ticks

from .test_live import _checkpoint


def test_a_try_from_a_snapshot_gives_rows_to_learn_from_and_names_nobody(session, tmp_path):
    policy, vocab = load_policy(_checkpoint(session, tmp_path))
    ticks = list(read_ticks(session))
    base = Extractor(24.0)
    for tick in ticks[:5]:
        base.apply(tick)
    chatty = ticks[4] | {"ev": [{"k": "chat", "txt": "hi"}, {"k": "ents", "v": [{"e": 1, "n": "Someone"}]}]}
    snap = {"session": "s", "start": 4, "kinds": ("minecraft:infested_cobblestone",), "human_broken": 1,
            "break_ticks": 5, "extractor": rl._crop(base, ticks[4]["p"]), "lead": [rl._plain(chatty)]}  # fmt: skip
    assert snap["lead"][0]["ev"] == [] and not snap["extractor"].state.ents
    rl.save(snap, tmp_path / "snap.npz")
    first, second = (rl.play(rl.load(tmp_path / "snap.npz"), policy, vocab, Decode(), seed, 30) for seed in (0, 1))
    again = rl.play(copy.deepcopy(snap), policy, vocab, Decode(), 0, 30)  # read back, it plays as it did
    assert all(np.array_equal(first["arrays"][key], again["arrays"][key]) for key in again["arrays"])
    arrays = first["arrays"]
    assert arrays["grid"].shape[0] == 30 and arrays["act_keys"].shape == (30, 9) and len(arrays["reward"]) == 30
    assert arrays["reward"].sum() == first["broken"]

    second["arrays"]["reward"][3] += 1.0  # as if this try had broken a block the other did not
    rl.worth([first, second], sharp=1.0, top=5.0)
    assert second["arrays"]["weight"][0] > first["arrays"]["weight"][0]  # what led up to it counts for more
    assert np.allclose(second["arrays"]["weight"][10:], first["arrays"]["weight"][10:])  # what came after does not

    arrays["goal_type"][:], arrays["look"][:, 3] = 2, 0.0  # told to mine, never on the block
    arrays["aim"][:] = [10.0 / 45.0, 0.0, 2.0, 0.0, 1.0]  # which is ten degrees to one side and can be hit
    arrays["aim"][20:, 4] = 0.0  # and later cannot
    rl.teach([first], share=0.5)
    assert arrays["weight"][:20].all() and not arrays["weight"][20:].any()
    assert arrays["act_keys"][:20, 7].all() and (arrays["act_yaw_bin"][:20] == arrays["act_yaw_bin"][0]).all()
