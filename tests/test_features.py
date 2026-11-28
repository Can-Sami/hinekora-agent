import json

import numpy as np

from hinekora_agent import features, geometry, labels
from hinekora_agent.actions import PITCH_MAX, YAW_MAX, from_bin, to_bin
from hinekora_agent.labels import find_breaks, find_goals
from hinekora_agent.session import read_ticks

from .conftest import ORE, _chunk


def test_the_break_is_found_with_what_it_was(session):
    (found,) = find_breaks(read_ticks(session))
    assert (found.tick, found.pos, found.kind) == (30, ORE, "minecraft:infested_cobblestone")


def test_ego_frame_and_view_direction_agree_with_minecraft():
    assert np.allclose(geometry.to_ego(np.array([0.0, 0.0, 1.0]), 0.0), [0, 0, 1])  # yaw 0 faces +z
    assert np.allclose(geometry.to_ego(np.array([-1.0, 0.0, 0.0]), 90.0), [0, 0, 1], atol=1e-9)  # yaw 90 faces -x
    assert np.allclose(geometry.to_ego(np.array([-1.0, 0.0, 0.0]), 0.0), [1, 0, 0])  # west is to the right
    assert np.allclose(geometry.direction(np.array(90.0), np.array(0.0)), [-1, 0, 0], atol=1e-9)
    assert np.allclose(geometry.direction(np.array(0.0), np.array(90.0)), [0, -1, 0], atol=1e-9)


def test_camera_bins_keep_small_turns_apart_and_clip_large_ones():
    assert from_bin(to_bin(np.array([0.0]), YAW_MAX), YAW_MAX)[0] == 0.0
    assert to_bin(np.array([0.5]), YAW_MAX)[0] != to_bin(np.array([3.0]), YAW_MAX)[0]
    assert from_bin(to_bin(np.array([500.0]), PITCH_MAX), PITCH_MAX)[0] == PITCH_MAX


def test_extract_pairs_each_state_with_the_next_input(session, tmp_path):
    summary = features.extract(session, tmp_path / "out")
    data = np.load(tmp_path / "out" / "features.npz")
    names = json.loads((tmp_path / "out" / "names.json").read_text())
    assert summary["rows"] == 59 and summary["breaks"] == 1
    assert data["valid"].all()
    assert np.allclose(data["act_yaw"][:4], 1.5) and np.allclose(data["act_yaw"][4:], 0.0)
    attack = data["act_keys"][:, 7]
    assert not attack[:4].any() and attack[4:30].all() and not attack[30:].any()

    # within reach from the first tick, so it is a BREAK until the block goes; after that the player stays put
    assert (data["goal_type"][:30] == labels.BREAK).all() and (data["goal_type"][30:] == labels.GO).all()
    assert names["blocks"][data["goal_kind"][0]] == "minecraft:infested_cobblestone" and data["goal_kind"][40] == 0
    goal = data["goal"][0]
    assert goal[1] == 1.0 and np.allclose(goal[2:5] * 16, [0.0, 65.5 - 66.62, 3.0], atol=1e-4)
    assert np.allclose(data["goal"][40, 2:6], 0.0)  # going nowhere: the goal is where the player stands
    assert data["boi_mask"][0].sum() == 1 and data["boi"][0, 0, 4] == 1.0  # one ore, exposed
    assert np.allclose(data["boi"][0, 0, :3] * 8, [0.0, 65.5 - 66.62, 3.0], atol=1e-4)  # where the goal is
    assert data["look"][10, 3] == 1.0  # looking at the goal block while digging
    assert names["items"][data["hotbar"][0, 0]] == "TITANIUM_DRILL_4"

    # the grid is [up][forward][right] around the feet: floor below, ore three ahead
    stone = names["blocks"].index("minecraft:stone")
    assert (data["grid"][0, 3] == stone).sum() > 0 and (data["grid"][0, 4:] == stone).sum() == 0
    assert names["blocks"][data["grid"][0, 4, 7 + 3, 7]] == "minecraft:infested_cobblestone"
    # the eye is above the ore: the level sight line passes over it, the one 20 degrees down hits it
    assert data["ray_dist"][0, 3 * 11 + 5] == 1.0
    assert abs(data["ray_dist"][0, 5 * 11 + 5] * features.RADIUS - 2.75) < 0.01
    assert names["blocks"][data["ray_kind"][0, 5 * 11 + 5]] == "minecraft:infested_cobblestone"


def _walk(count: int, speed: float) -> list[dict]:
    return [{"p": [0.5, 65.0, 0.5 + speed * t], "ev": []} for t in range(count)]


def test_a_walk_aims_a_few_blocks_ahead_and_ends_where_the_player_stops_or_starts_mining():
    ticks = _walk(100, 0.2) + [{"p": [0.5, 65.0, 20.3], "ev": []}] * 50
    goals = find_goals(ticks, [])
    assert goals[0].command == labels.GO and abs(goals[0].point[2] - 6.5) < 1e-6  # the first tick 6 blocks on
    assert goals[90].point[2] == 20.3 and goals[149].point[2] == 20.3  # nearer than that: where the walk ends

    mined = labels.Break(120, (0, 66, 22), "minecraft:stone")
    goals = find_goals(ticks, [mined])
    assert [g.command for g in goals[84:87]] == [labels.GO, labels.GO, labels.BREAK]  # within reach from tick 86
    assert goals[119].block == (0, 66, 22) and goals[120].command == labels.GO
    assert abs(goals[70].point[2] - 17.7) < 1e-6  # the carrot stops where the player came within reach

    gap = _walk(60, 0.2)
    gap[30]["ev"] = [{"k": "world"}]
    assert find_goals(gap, [])[25].point[2] == gap[29]["p"][2]  # never into the next world
    assert find_goals([{"ev": []}, *_walk(3, 0.2)], [])[0] is None  # no player, no goal


def test_a_teleport_is_its_own_command_and_no_walk_aims_across_it():
    void = {"k": "held", "v": {"sb": "ASPECT_OF_THE_VOID", "name": "Aspect of the Void"}}
    ticks = [{"p": [0.5, 65.0, 0.5 + 0.2 * t], "ev": [], "km": []} for t in range(60)]
    ticks += [{"p": [0.5, 65.0, 22.5 + 0.2 * t], "ev": [], "km": []} for t in range(40)]  # ten blocks on at tick 60
    ticks[50]["ev"] = [void]
    ticks[57]["km"] = ["use"]  # the server answers three ticks later
    ticks[80]["km"] = ["use"]  # a click that moved nobody
    kept = labels.slim(ticks)
    warps = labels.find_warps(kept)
    assert warps == [labels.Warp(57, 60)]
    goals = find_goals(kept, [], warps)
    assert [g.command for g in goals[36:38]] == [labels.GO, labels.WARP]  # twenty ticks before the click
    assert all(g.command == labels.WARP and g.point == (0.5, 65.0, 22.5) for g in goals[37:60])
    assert goals[60].command == labels.GO
    assert goals[20].point[2] == ticks[37]["p"][2]  # the walk before it ends where the teleport began

    drill = labels.slim([t | {"ev": [e for e in t["ev"] if e is not void]} for t in ticks])
    assert labels.find_warps(drill) == []  # the same jump with nothing in hand is not one


def _hops(item: str, hops: int, clicks: int) -> list[dict]:
    """A player who right-clicks `item` every 20 ticks; the first `hops` clicks carry them ten blocks on."""
    ticks, z = [], 0.5
    for click in range(clicks):
        for t in range(20):
            z += 10.0 if t == 13 and click < hops else 0.0
            ticks.append({"p": [0.5, 65.0, z], "ev": [], "km": ["use"] if t == 10 else []})
    ticks[0]["ev"] = [{"k": "held", "v": {"sb": item}}]
    return labels.slim(ticks)


def test_what_teleports_is_read_off_the_session_and_not_off_a_name():
    assert len(labels.find_warps(_hops("ASPECT_OF_THE_END", 1, 1))) == 1  # one of the items known to
    hook = _hops("SOME_HOOK", 4, 5)  # no name here: four clicks of five carried the player on
    warps = labels.find_warps(hook)
    assert [warp.click for warp in warps] == [10, 30, 50, 70] and warps[0].item == "SOME_HOOK"
    assert labels.find_uses(hook, warps) == []  # and its click that moved nobody is no USE of something else
    assert labels.find_warps(_hops("TITANIUM_DRILL_4", 1, 12)) == []  # once in twelve clicks: the server, not it
    assert labels.find_warps(_hops("TITANIUM_DRILL_4", 2, 2)) == []  # twice is not yet time and again
    assert len(labels.find_uses(_hops("TITANIUM_DRILL_4", 1, 12))) == 12


def test_the_far_goal_looks_past_a_teleport_and_stops_where_mining_starts():
    void = {"k": "held", "v": {"sb": "ASPECT_OF_THE_VOID", "name": "Aspect of the Void"}}
    ticks = [{"p": [0.5, 65.0, 0.5 + 0.2 * t], "ev": [], "km": []} for t in range(60)]
    ticks += [{"p": [0.5, 65.0, 22.5 + 0.2 * t], "ev": [], "km": []} for t in range(40)]
    ticks[50]["ev"], ticks[57]["km"] = [void], ["use"]
    kept = labels.slim(ticks)
    free = find_goals(kept, [])
    assert free[57].command == labels.GO and free[57].point[2] == 22.5  # no WARP: the carrot is over the jump
    far = labels.find_far(kept, free)
    assert far[0][2] == 22.5 and far[57][2] == ticks[99]["p"][2]  # twenty blocks on; or where the walk ends
    mined = labels.Break(99, (0, 66, 30), "minecraft:stone")
    stop = labels.find_far(kept, find_goals(kept, [mined]))
    assert stop[98] is None and stop[60][2] < 27.0  # not while mining, and no further than where it began


def test_the_aim_is_how_far_the_crosshair_is_from_the_part_of_the_block_that_can_be_hit():
    extractor = features.Extractor(24.0)
    extractor.world.put_chunk(_chunk())
    world, eye, centre = extractor.world, np.array([8.5, 66.62, 2.5]), np.array([8, 65, 2])
    goal = labels.Goal(labels.BREAK, (8.5, 66.5, 5.5), (8, 66, 5), "minecraft:stone")
    aim = lambda yaw: extractor._aim(goal, world.cube(*centre, features.RADIUS), eye, centre, yaw, 0.0)  # noqa: E731
    world.set_block(8, 66, 5, "minecraft:stone")
    assert np.allclose(aim(0.0)[:4], 0.0, atol=0.4) and aim(0.0)[4] == 1.0  # looking straight at it
    right = aim(-30.0)  # looking 30 degrees off: the turn back, as far as its near edge
    assert 18.0 < right[0] * 45.0 < 26.0 and right[2] == 2.0
    eye = np.array([7.2, 66.62, 2.5])  # from the side: a block in front of it hides the half behind
    to_middle = float(-np.degrees(np.arctan2(1.3, 3.0)))
    assert np.allclose(aim(to_middle)[:4], 0.0, atol=0.4)
    world.set_block(8, 66, 4, "minecraft:dirt")
    assert abs(aim(to_middle)[2]) * 5.0 > 2.0 and aim(to_middle)[4] == 1.0  # its middle is hidden; the near half shows
    world.set_block(7, 66, 4, "minecraft:dirt")
    assert aim(to_middle)[4] == 0.0  # nothing of it shows
    for x in (7, 8):
        world.set_block(x, 66, 4, "minecraft:air")
    eye = np.array([8.5, 66.62, 2.5])
    world.set_block(8, 66, 5, "minecraft:glass_pane[east=false,north=true,south=true,west=false]")
    assert 3.0 < aim(-5.0)[2] * 5.0 < 5.0  # edge-on, the pane is a strip: 5 degrees off is off it
    world.set_block(8, 66, 5, "minecraft:glass_pane[east=true,north=false,south=false,west=true]")
    assert np.allclose(aim(-5.0)[:4], 0.0, atol=0.4)  # face-on it fills the cell
    assert not extractor._aim(goal, world.cube(*centre, 16), eye, centre, 40.0, 0.0, [8, 66, 5])[:4].any()  # on it
    walk = extractor._aim(labels.Goal(labels.GO, (8.5, 65.0, 6.5)), world.cube(*centre, 16), eye, centre, 0.0, 0.0)
    assert not walk.any()


def test_a_block_that_goes_after_the_crosshair_has_left_it_is_still_a_break():
    look = lambda b: {"b": b, "id": "minecraft:lime_stained_glass", "d": 2.0}  # noqa: E731
    dig = lambda t, b: {"look": look(b), "dig": {"b": b, "p": 0.0}, "ev": []}  # noqa: E731
    first, second = [1, 65, 3], [2, 65, 3]
    ticks = [dig(t, first) for t in range(10)] + [dig(t, second) for t in range(10, 14)]
    ticks[12]["ev"] = [{"k": "blk", "b": first, "id": "minecraft:air"}]  # two ticks after the player moved on
    ticks += [{"ev": [{"k": "blk", "b": second, "id": "minecraft:air"}]}]
    ticks += [{"ev": []} for _ in range(10)] + [{"ev": [{"k": "blk", "b": [9, 65, 3], "id": "minecraft:air"}]}]
    found = find_breaks(ticks)
    assert [(b.tick, b.pos) for b in found] == [(10, (1, 65, 3)), (14, (2, 65, 3))]
    goals = find_goals([t | {"p": [1.5, 65.0, 1.5]} for t in ticks], found)
    assert goals[9].block == (1, 65, 3) and goals[10].block == (2, 65, 3)
