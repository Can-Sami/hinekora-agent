"""The second interface: commands that need no name to be carried out."""

import numpy as np

from hinekora_agent import features, labels
from hinekora_agent.dataset import Windows, _lookup, archetypes, build_vocab, load_session, windows
from hinekora_agent.live import Decode, Live, Sequencer, load_policy
from hinekora_agent.model import Config
from hinekora_agent.session import read_ticks
from hinekora_agent.train import Run, losses, train
from hinekora_agent.world import ARCHETYPES, World, archetype

from .conftest import _chunk


def _tick(**more) -> dict:
    return {"p": [0.5, 65.0, 0.5], "km": [], "ev": [], "slot": 2} | more


def test_a_fight_is_the_clicks_on_one_mob_and_holding_the_button_over_it_is_not():
    zombie = {"e": 7, "t": "zombie", "n": "Crypt Ghoul"}
    ticks = [_tick() for _ in range(80)]
    for click in (30, 38, 46):  # three clicks on the same mob
        ticks[click] = _tick(km=["attack"], look=zombie)
    for held in range(60, 70):  # the button already down when the view passes over another: mining does that
        ticks[held] = _tick(km=["attack"], look={"e": 9, "t": "zombie"} if held > 64 else None)
    ticks[75] = _tick(km=["attack"], look={"e": 11, "t": "player"})  # a click on a player is not a fight
    kept = labels.slim(ticks)
    assert labels.find_fights(kept) == [labels.Fight(30, 46, 7, "zombie", 2, 3)]
    goals = labels.find_goals(kept, [], fights=labels.find_fights(kept))
    assert [g.command for g in goals[9:11]] == [labels.GO, labels.ATTACK]  # twenty ticks before the first click
    assert all(g.command == labels.ATTACK and g.entity == 7 and g.slot == 2 for g in goals[10:46])
    assert goals[46].command == labels.GO and goals[30].target == labels.ENTITY


def test_a_right_click_is_a_use_of_what_was_held_at_what_the_crosshair_was_on():
    pigeon = {"k": "held", "v": {"sb": "ROYAL_PIGEON"}}
    chest = {"b": [3, 65, 0], "id": "minecraft:chest[facing=north]", "d": 2.0}
    ticks = [_tick() for _ in range(60)]
    ticks[5]["ev"] = [pigeon]
    ticks[20] = _tick(km=["use"])
    ticks[40] = _tick(km=["use"], look=chest, slot=4)
    kept = labels.slim(ticks)
    uses = labels.find_uses(kept)
    assert uses == [labels.Use(20, 2, "ROYAL_PIGEON"), labels.Use(40, 4, "ROYAL_PIGEON", (3, 65, 0), "minecraft:chest")]
    goals = labels.find_goals(kept, [], uses=uses)
    assert [g.command for g in goals[9:11]] == [labels.GO, labels.USE] and goals[20].command == labels.GO
    assert goals[15].target == labels.NOTHING and goals[15].slot == 2 and goals[15].stand is None
    assert goals[35].target == labels.BLOCK and goals[35].point == (3.5, 65.5, 0.5) and goals[35].slot == 4
    assert goals[35].stand == (0.5, 65.0, 0.5)  # a click on a block is made from somewhere

    void = {"k": "held", "v": {"sb": labels.WARP_ITEM}}
    ticks[5]["ev"] = [void]
    assert labels.find_uses(labels.slim(ticks)) == []  # the teleport item is a WARP's, landed or not


def test_a_block_the_vocabulary_does_not_have_is_its_archetype():
    assert [archetype(name) for name in ("minecraft:mangrove_log", "minecraft:mangrove_slab[type=bottom]",
                                         "minecraft:water", "minecraft:iron_bars", "minecraft:torch",
                                         "minecraft:cave_air")] == [
        "?solid", "?half", "?liquid", "?pane", "?thin", "minecraft:air"]  # fmt: skip
    vocab = {"blocks": ["minecraft:air", "?", *ARCHETYPES, "minecraft:stone", "minecraft:oak_slab"]}
    local = ["minecraft:stone", "minecraft:mangrove_log", "minecraft:oak_slab[type=top]",
             "minecraft:glass_pane[north=true]", "minecraft:void_air"]  # fmt: skip
    found = _lookup(local, vocab["blocks"], blocks=True)
    names = [vocab["blocks"][i] for i in found]
    assert names == ["minecraft:stone", "?solid", "minecraft:oak_slab", "?pane", "minecraft:air"]
    hidden = [vocab["blocks"][i] for i in archetypes(vocab)]
    assert hidden[-2:] == ["?solid", "?half"] and hidden[0] == "minecraft:air" and hidden[2] == "?solid"
    old = ["minecraft:air", "?", "minecraft:stone"]  # a vocabulary from before: one entry for all it does not have
    assert _lookup(["minecraft:mangrove_log"], old, blocks=True)[0] == 1


def test_the_sequencer_fights_a_wanted_mob_that_is_close_and_heads_for_one_that_is_not():
    world = World()
    world.put_chunk(_chunk())
    zombie = {"e": 5, "t": "zombie", "p": [8.5, 65.0, 5.5]}
    pig = {"e": 6, "t": "pig", "p": [8.5, 65.0, 3.5]}
    sequencer = Sequencer((), mobs=("zombie",), weapon=3)
    here = {"p": [8.5, 65.0, 2.5], "r": [0.0, 0.0]}
    goal = sequencer.goal(world, here, [pig, zombie])  # the pig is nearer and not wanted
    assert (goal.command, goal.entity, goal.slot, goal.target) == (labels.ATTACK, 5, 3, labels.ENTITY)
    assert goal.point == (8.5, 65.9, 5.5)  # its middle
    walk = sequencer.goal(world, here, [pig, zombie | {"p": [8.5, 65.0, 13.5]}])  # it backs off: after it
    assert walk.command == labels.GO and sequencer.gone == 0 and sequencer.way[-1][2] > 10
    stay = sequencer.goal(world, here, [pig])
    assert stay.command == labels.GO and sequencer.gone == 1 and sequencer.mob is None
    assert Sequencer(("minecraft:stone",)).goal(world, here, [zombie]).command != labels.ATTACK  # no mobs asked for


def test_live_sends_a_policy_of_the_second_interface_after_a_mob(session, tmp_path):
    features.extract(session, tmp_path / "features" / session.name)
    run = Run(tmp_path / "features", tmp_path / "run", steps=1, batch=2, length=32, stride=16, overfit=4, threads=1,
              device="cpu")  # fmt: skip
    train(run, Config(interface=2, stand=True, far=True, aim=True))
    policy, vocab = load_policy(tmp_path / "run" / "policy.pt")
    live = Live(policy, vocab, (), 24.0, seed=0, mobs=("zombie",))
    zombie = {"e": 5, "t": "zombie", "p": [2.5, 65.0, 2.5]}
    replies = [live.step(tick | {"ev": [*tick["ev"], {"k": "ents", "v": [zombie]}]}) for tick in read_ticks(session)]
    assert replies[30]["goal"][0] == labels.ATTACK and replies[30]["goal"][1:] == [2.5, 65.9, 2.5]
    assert int(live.seen["goal_target"]) == labels.ENTITY and int(live.seen["goal_slot"]) == 1  # slot 0: no weapon
    assert live.seen["ents"][0, 0, 0, 8] == 1.0 and live.seen["ent_mask"][0, 0].sum() == 1  # marked as the goal
    old = Live(*load_policy(_old(session, tmp_path)), (), 24.0, seed=0, mobs=("zombie",))
    assert old.sequencer.mobs == ()  # a policy that knows three commands is not sent after mobs


def test_a_window_with_the_hotbar_dealt_again_shows_asks_for_and_takes_the_item_where_it_now_is(session, tmp_path):
    features.extract(session, tmp_path / "f" / session.name)
    vocab = build_vocab([tmp_path / "f" / session.name], plain=True)
    arrays = load_session(tmp_path / "f" / session.name, vocab)
    chosen = windows([arrays], 32, 16)
    plain = Windows([arrays], chosen, 32, 8)[0]
    assert int(plain["hotbar"][0].argmax()) == 0 and (plain["slot"] == 0).all()  # the drill, in the first slot
    tries = (Windows([arrays], chosen, 32, 8, shuffle=1.0, seed=seed)[0] for seed in range(20))
    dealt = next(item for item in tries if item["hotbar"][0].argmax() != 0)  # a deal that moved the drill
    moved = int(dealt["hotbar"][0].argmax())
    assert (dealt["hotbar"] > 0).sum(1).max() == 1 and (dealt["hotbar"].argmax(1)[:30] == moved).all()
    assert (dealt["goal_slot"][:30] == moved + 1).all() and (dealt["goal_slot"][30:] == 0).all()  # asked for there
    assert (dealt["slot"] == moved).all() and (dealt["prev_slot"] == moved).all()  # and the player took it there
    assert (dealt["self"][:, 13 + moved] == 1.0).all() and (dealt["self"][:, 13:22].sum(1) == 1.0).all()
    assert (dealt["grid"] == plain["grid"]).all() and (dealt["keys"] == plain["keys"]).all()  # nothing else moves


def test_the_aim_is_helped_onto_a_block_the_policy_stays_off_and_then_held_there(session, tmp_path):
    features.extract(session, tmp_path / "features" / session.name)
    policy, vocab = load_policy(_old(session, tmp_path))
    live = Live(policy, vocab, (), 24.0, Decode(assist=12.0, patience=2, share=0.5, nudge=0))
    goal = labels.Goal(labels.BREAK, (0.5, 65.5, 3.5), (0, 65, 3), "minecraft:stone")
    aside = np.array([1.0, 0.0, 0.0, 0.0, 0.0])  # the crosshair on some other block

    def row(turn: float, tilt: float, in_reach: bool = True, on: bool = False) -> dict:
        return {"aim": np.array([turn / 45.0, tilt / 45.0, 0.0, 0.0, float(in_reach)]),
                "look": np.array([1.0, 0.0, 0.0, 1.0, 0.0]) if on else aside}  # fmt: skip

    off = row(4.0, -2.0)  # four degrees to turn and two to tilt, with a part of it that a click would reach
    assert live._assist(goal, off) is None and live._assist(goal, off) is None  # two ticks are the policy's
    assert live._assist(goal, off) == (2.0, -1.0)  # then half the way, each tick
    on = row(0.0, 0.0, on=True)
    assert live._assist(goal, on) is None  # on it: the policy's own turn again, as far as it stays on
    live.extractor.world.put_chunk(_chunk())  # the block, three ahead and a little below the eye
    here = {"p": [0.5, 65.0, 0.5], "r": [0.0, 20.0], "v": [0.0, -0.08, 0.0], "og": True}
    assert live._stay(goal, on, here, 1.0, 0.5) == (1.0, 0.5)  # a turn that leaves it on the block: all of it
    assert live._stay(goal, on, here, 12.0, 0.0) == (6.0, 0.0)  # one that takes it off: the half that does not
    assert live._stay(goal, on, here, 60.0, 0.0) == (0.0, 0.0)  # or none of it
    assert live._stay(goal, on, here | {"v": [-0.3, 0.0, 0.0]}, 6.0, 0.0) == (3.0, 0.0)  # less, carried that way
    assert live._stay(goal, off, here, 1.0, 0.5) is None  # not on it: that is `_assist`'s
    assert live._assist(goal, off) == (2.0, -1.0)  # slipped off: put back at once
    other = labels.Goal(labels.BREAK, (5.5, 65.5, 3.5), (5, 65, 3), "minecraft:stone")
    assert all(live._assist(other, row(40.0, 0.0)) is None for _ in range(5))  # a turn that far is the policy's
    assert all(live._assist(other, row(4.0, 0.0, in_reach=False)) is None for _ in range(5))  # nothing to hit
    walk = labels.Goal(labels.GO, (0.5, 65.0, 9.5))
    assert all(live._assist(walk, off) is None for _ in range(5))  # a walk has nothing to aim at
    mob = labels.Goal(labels.ATTACK, (0.5, 65.9, 3.5), entity=7)
    assert [live._assist(mob, off) for _ in range(3)][-1] == (2.0, -1.0)  # a mob is aimed at as a block is
    assert live._assist(mob, row(0.0, 0.0, on=True)) is None  # and not held: it moves
    alone = Live(policy, vocab, (), 24.0, Decode(assist=0.0, nudge=0))
    assert all(alone._assist(goal, off) is None for _ in range(5))


def test_a_walk_that_does_not_start_is_set_going(session, tmp_path):
    features.extract(session, tmp_path / "features" / session.name)
    policy, vocab = load_policy(_old(session, tmp_path))
    live = Live(policy, vocab, (), 24.0, Decode(assist=0.0, nudge=3, share=0.5))
    goal = labels.Goal(labels.GO, (0.5, 65.0, 6.5))
    # six blocks off, 30 degrees to one side
    row = {"goal": np.array([1.0, 1.0, 0.0, 0.0, 0.0, np.log1p(6.0) / 4.0, 0.5, 0.866, 0.0])}
    still = {"v": [0.0, 0.0, 0.0], "og": True}
    keys = ["sneak", "back"]
    assert [live._nudge(goal, row, still, keys, 1.0) for _ in range(3)] == [1.0] * 3 and keys == ["sneak", "back"]
    assert abs(live._nudge(goal, row, still, keys, 1.0) - 15.0) < 0.01 and keys == ["sneak", "fwd"]  # half way round
    assert "jump" not in keys
    live._nudge(goal, row, still | {"hc": True}, keys, 1.0)
    assert "jump" in keys  # against something: over it
    walking = ["fwd"]
    assert live._nudge(goal, row, {"v": [0.0, 0.0, 0.2], "og": True}, walking, 1.0) == 1.0 and walking == ["fwd"]
    near = {"goal": np.array([1.0, 1.0, 0.0, 0.0, 0.0, np.log1p(0.5) / 4.0, 0.5, 0.866, 0.0])}
    idle = []
    assert [live._nudge(goal, near, still, idle, 1.0) for _ in range(6)] == [1.0] * 6 and idle == []  # there already
    block = labels.Goal(labels.BREAK, (0.5, 65.5, 3.5), (0, 65, 3), "minecraft:stone")
    assert [live._nudge(block, row, still, idle, 1.0) for _ in range(6)] == [1.0] * 6 and idle == []  # not a walk


def test_the_slot_a_command_names_is_taken_if_the_policy_does_not(session, tmp_path):
    features.extract(session, tmp_path / "features" / session.name)
    run = Run(tmp_path / "features", tmp_path / "run", steps=1, batch=2, length=32, stride=16, overfit=4, threads=1,
              device="cpu")  # fmt: skip
    train(run, Config(interface=2, stand=True, far=True, aim=True))
    policy, vocab = load_policy(tmp_path / "run" / "policy.pt")

    def slots(decode: Decode) -> list[int]:
        live = Live(policy, vocab, ("minecraft:infested_cobblestone",), 24.0, decode, seed=0)
        live.sequencer.tool = 5  # the drill is said to be in the sixth slot; the game has the first in hand
        return [live.step(tick).get("slot", 0) for tick in list(read_ticks(session))[:29]]

    assert slots(Decode(take=3, switch=2.0))[-1] == 5  # this policy never switches by itself: taken for it
    assert set(slots(Decode(take=0, switch=2.0))) == {0}  # left alone, it stays where it is


def test_sprint_is_held_for_the_policy_which_is_not_asked_for_it_nor_shown_it(session, tmp_path):
    features.extract(session, tmp_path / "features" / session.name)
    run = Run(tmp_path / "features", tmp_path / "run", steps=1, batch=2, length=32, stride=16, overfit=4, threads=1,
              device="cpu")  # fmt: skip
    train(run, Config(interface=2, stand=True, far=True, aim=True))
    policy, vocab = load_policy(tmp_path / "run" / "policy.pt")
    assert vocab["sprint"] == "held"
    live = Live(policy, vocab, ("minecraft:infested_cobblestone",), 24.0, seed=0)
    replies = [live.step(tick | {"spr": True}) for tick in read_ticks(session)]
    assert all("sprint" in reply["keys"] for reply in replies[21:])  # down from the first tick it plays
    assert float(live.seen["self"][0, 0, 7]) == 0.0  # sprinting, and not told so

    arrays = load_session(tmp_path / "features" / session.name, vocab)
    item = {key: value[None] for key, value in Windows([arrays], windows([arrays], 32, 16), 32, 8)[0].items()}
    logits, _ = policy(item)
    other = item | {"keys": item["keys"].clone()}
    other["keys"][..., 6] = 1.0 - other["keys"][..., 6]  # the player's sprint key the other way on every tick
    assert losses(logits, item, skip=(6,))["keys"] == losses(logits, other, skip=(6,))["keys"]  # nothing to learn
    assert losses(logits, item)["keys"] != losses(logits, other)["keys"]


def _old(session, tmp_path):
    train(Run(tmp_path / "features", tmp_path / "old", steps=1, batch=2, length=32, stride=16, overfit=4, threads=1,
              device="cpu"))  # fmt: skip
    return tmp_path / "old" / "policy.pt"


def test_a_break_says_which_slot_and_where_to_stand_and_hiding_names_keeps_the_goal_marked(session, tmp_path):
    features.extract(session, tmp_path / "f" / session.name)
    vocab = build_vocab([tmp_path / "f" / session.name], plain=True)
    arrays = load_session(tmp_path / "f" / session.name, vocab)
    assert (arrays["goal_slot"][:30] == 1).all() and (arrays["goal_slot"][30:] == 0).all()  # slot 0, then no say
    assert (arrays["goal_target"][:30] == labels.BLOCK).all() and (arrays["goal_target"][30:] == labels.POINT).all()
    assert arrays["stand"][0, 0] == 1.0 and np.allclose(arrays["stand"][0, 2:6], 0.0)  # mined from where it stands
    assert not arrays["stand"][40].any()  # a walk has no place to stand

    chosen = windows([arrays], 32, 16)
    plain = Windows([arrays], chosen, 32, 8)[0]
    hidden = Windows([arrays], chosen, 32, 8, hide=1.0, anonymous=archetypes(vocab))[0]
    ore = vocab["blocks"].index("minecraft:infested_cobblestone")
    solid = vocab["blocks"].index("?solid")
    assert (plain["grid"] == ore).sum() > 0 and (hidden["grid"] == ore).sum() == 0
    assert set(np.unique(hidden["grid"]).tolist()) == {0, solid} and int(hidden["goal_kind"][0]) == solid
    assert plain["grid_goal"].sum() > 0 and (plain["grid_goal"] == hidden["grid_goal"]).all()
    assert ((plain["grid"] == ore) == plain["grid_goal"])[:30].all()  # the marks are the goal's blocks
    assert (hidden["hotbar"] <= 1).all() and (plain["hotbar"] > 1).any()
