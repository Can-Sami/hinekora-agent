import json

import numpy as np

from hinekora_agent import features, geometry
from hinekora_agent.actions import PITCH_MAX, YAW_MAX, from_bin, to_bin
from hinekora_agent.labels import find_breaks
from hinekora_agent.session import read_ticks

from .conftest import ORE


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

    # until the block breaks the goal is that block, in view from the first tick
    assert (data["goal_type"][:30] == features.GOAL_BREAK).all() and (data["goal_type"][30:] == 0).all()
    assert names["blocks"][data["goal_kind"][0]] == "minecraft:infested_cobblestone"
    goal = data["goal"][0]
    assert goal[1] == 1.0 and np.allclose(goal[2:5] * 16, [0.0, 65.5 - 66.62, 3.0], atol=1e-4)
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
