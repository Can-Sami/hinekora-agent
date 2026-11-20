import numpy as np

from hinekora_agent.sim import Player, Sim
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
