import numpy as np

from hinekora_agent import exam, rl
from hinekora_agent.features import Extractor
from hinekora_agent.labels import BREAK, GO
from hinekora_agent.live import load_policy
from hinekora_agent.session import read_ticks

from .conftest import ORE
from .test_live import _checkpoint

KIND = "minecraft:infested_cobblestone"


def test_a_case_gives_the_policy_one_command_and_times_it(session, tmp_path):
    policy, vocab = load_policy(_checkpoint(session, tmp_path))
    ticks = list(read_ticks(session))

    def snap() -> dict:
        base = Extractor(24.0)
        for tick in ticks[:5]:
            base.apply(tick)
        return {"extractor": rl._crop(base, ticks[4]["p"]), "lead": [rl._plain(ticks[4])]}

    hit = {"skill": "hit", "start": 4, "block": ORE, "kind": KIND, "human": 25, "human_first": 1, "break_ticks": 5}
    result = exam.run(snap(), hit, policy, vocab)
    assert result["skill"] == "hit"
    assert result["ticks"] <= 75
    assert "angle" in result
    warp = {"skill": "warp", "start": 4, "point": (0.5, 65.0, 8.5), "human": 20}
    assert exam.run(snap(), warp, policy, vocab) is None  # no teleport item on the hotbar
    plan = [(ORE, KIND, ticks[4]["p"])]
    follow = {"skill": "follow", "start": 4, "plan": plan, "human": 400, "blocks": 1, "kinds": [KIND], "break_ticks": 5}
    result = exam.run(snap(), follow, policy, vocab)
    assert result["player_mined"] == 1
    assert result["ticks"] == exam.FOLLOW
    line = exam.marks([result, result | {"mined": 1}])["follow"]
    assert line["cases"] == 2
    assert line["player_mined"] == 1


def test_the_stand_in_sequencer_follows_the_plan_block_by_block():
    world = Extractor(24.0).world
    from .conftest import _chunk

    world.put_chunk(_chunk())
    world.set_block(5, 65, 9, KIND)
    plan = [(ORE, KIND, [0.5, 65.0, 1.5]), ((5, 65, 9), KIND, [5.5, 65.0, 7.5])]
    fixed = exam.Fixed({"skill": "follow", "plan": plan})
    here = {"p": [0.5, 65.0, 1.5]}
    assert fixed.goal(world, here).command == BREAK
    assert fixed.block == ORE
    world.set_block(*ORE, "minecraft:bedrock")  # mined: on to the next, which is out of reach from here
    goal = fixed.goal(world, here)
    assert goal.command == GO
    assert np.allclose(goal.point, (5.5, 65.0, 7.5))
    assert fixed.block == (5, 65, 9)
    assert fixed.goal(world, {"p": [5.5, 65.0, 7.5]}).command == BREAK
    world.set_block(5, 65, 9, "minecraft:bedrock")
    assert fixed.goal(world, here).command == GO  # the plan is done: stay
    assert fixed.block is None
