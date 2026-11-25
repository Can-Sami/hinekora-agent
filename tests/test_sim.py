import numpy as np

from hinekora_agent.sim import Player, Sim, Start, family, mean, rollouts
from hinekora_agent.world import World

from .conftest import ORE, _chunk


def _sim(**player) -> Sim:
    world = World()
    world.put_chunk(_chunk())
    start = {"pos": np.array([8.5, 65.0, 2.5]), "yaw": 0.0, "pitch": 0.0} | player
    return Sim(world, Player(**start), ("minecraft:infested_cobblestone",), break_ticks=5)


def test_sprinting_reaches_vanilla_speed_and_a_wall_stops_it():
    sim = _sim()
    lines = [sim.tick({"keys": ["fwd", "sprint"]}) for _ in range(30)]
    speed = lines[-1]["p"][2] - lines[-2]["p"][2]
    assert abs(speed - 0.2806) < 0.002 and lines[-1]["og"] and lines[-1]["p"][1] == 65.0
    sim.world.set_block(8, 65, 14, "minecraft:stone")
    lines = [sim.tick({"keys": ["fwd", "sprint"]}) for _ in range(30)]
    assert abs(lines[-1]["p"][2] - 13.7) < 0.01 and lines[-1].get("hc")
    sim.tick({"keys": ["fwd", "jump"]})  # one block up is a jump away
    lines = [sim.tick({"keys": ["fwd"]}) for _ in range(14)]
    assert lines[-1]["p"][1] == 66.0 and lines[-1]["p"][2] > 14.0


def test_turning_and_strafing_follow_minecraft_axes():
    sim = _sim()
    line = sim.tick({"keys": ["fwd"], "yaw": 90.0})  # yaw 90 faces -x
    assert line["r"] == [90.0, 0.0] and line["p"][0] < 8.5 and line["p"][2] == 2.5
    sim = _sim()
    assert sim.tick({"keys": ["left"]})["p"][0] > 8.5  # facing +z, left is +x


def test_holding_attack_on_a_wanted_block_breaks_it():
    sim = _sim(pos=np.array([0.5, 65.0, 0.5]), pitch=25.0)
    first = sim.tick({"keys": ["attack"]})
    assert tuple(first["look"]["b"]) == ORE and first["dig"]["b"] == list(ORE)
    lines = [sim.tick({"keys": ["attack"]}) for _ in range(4)]
    assert {"k": "blk", "b": list(ORE), "id": "minecraft:bedrock"} in lines[-1]["ev"] and sim.broken == 1
    floor = _sim(pitch=80.0)
    assert all("dig" not in floor.tick({"keys": ["attack"]}) for _ in range(10))  # stone is not wanted


def test_a_policy_plays_the_sim_from_a_recorded_moment(session, tmp_path):
    from hinekora_agent.live import load_policy

    from .test_live import _checkpoint

    policy, vocab = load_policy(_checkpoint(session, tmp_path))
    assert "minecraft:blue_stained_glass_pane" in family("minecraft:red_stained_glass") and family("x") == ("x",)
    start = Start(session, 25, family("minecraft:infested_cobblestone"), 1)
    (result,) = list(rollouts(policy, vocab, [start], 40, speed=0.1))
    assert result["ticks"] == 40 and result["human_broken"] == 1 and result["break"] + result["go"] > 0
    assert mean([result, result])["rollouts"] == 2


def test_the_teleport_item_carries_the_player_ahead_until_something_is_in_the_way():
    sim = _sim(pos=np.array([8.5, 65.0, 2.5]), slot=2)
    sim.warp_slot = 2
    lines = [sim.tick({"keys": ["use"], "slot": 2}) for _ in range(4)]  # held down: one click
    assert lines[2]["p"][2] == 2.5 and lines[3]["p"][::2] == [8.5, 14.5]  # twelve blocks on, three ticks after
    assert lines[3]["ev"][-1]["k"] == "tp" and sim.warped == 1
    short = _sim(pos=np.array([8.5, 65.0, 2.5]), slot=2)
    short.warp_slot = 2
    short.world.set_block(8, 66, 9, "minecraft:stone")
    lines = [short.tick({"keys": ["use"], "slot": 2}) for _ in range(4)]
    assert lines[3]["p"][::2] == [8.5, 8.5]  # stopped short of the block at eye height
    other = _sim()
    assert [other.tick({"keys": ["use"]}) for _ in range(5)][-1]["p"][2] == 2.5  # another item: nothing
    held = _sim(pos=np.array([0.5, 65.0, 0.5]), pitch=25.0, slot=2)
    held.warp_slot = 2
    assert all("dig" not in held.tick({"keys": ["attack"]}) for _ in range(6))  # it does not mine


def test_a_ramp_of_snow_is_walked_up_and_a_whole_block_is_not():
    sim = _sim()
    for step, z in enumerate(range(5, 12)):  # each a layer thicker than the last, then the block they lead up to
        sim.world.set_block(8, 65, z, f"minecraft:snow[layers={step + 2}]")
    for x in (7, 8, 9):
        sim.world.set_block(x, 65, 12, "minecraft:snow_block")
    lines = [sim.tick({"keys": ["fwd"]}) for _ in range(50)]
    assert lines[-1]["p"][1] == 66.0 and lines[-1]["p"][2] > 12.0 and not any("hc" in line for line in lines)
    sim = _sim()
    sim.world.set_block(8, 65, 6, "minecraft:snow_block")
    lines = [sim.tick({"keys": ["fwd"]}) for _ in range(40)]
    assert lines[-1]["p"][1] == 65.0 and lines[-1]["p"][2] < 6.0 and "hc" in lines[-1]  # that takes a jump
    sim.world.set_block(8, 65, 6, "minecraft:stone_slab[type=bottom]")
    lines = [sim.tick({"keys": ["fwd"]}) for _ in range(20)]
    assert lines[-1]["p"][2] > 6.3  # half a block: up and over


def test_the_crosshair_goes_past_a_pane_seen_edge_on():
    pane = "minecraft:lime_stained_glass_pane"
    sim = _sim()
    sim.world.set_block(8, 66, 5, pane + "[east=false,north=true,south=true,west=false]")  # runs along z
    sim.world.set_block(8, 66, 6, "minecraft:stone")
    assert sim.tick({})["look"]["id"] == pane  # straight at its post
    sim.player.pos[0] = 8.8
    assert sim.tick({})["look"]["b"] == [8, 66, 6]  # beside the post, along the pane: it is not in the way
    sim.world.set_block(8, 66, 5, pane + "[east=true,north=false,south=false,west=true]")  # across the view
    assert sim.tick({})["look"]["id"] == pane
    sim.world.set_block(8, 66, 5, "minecraft:air")
    assert sim.world.pane(8, 66, 5) is None
