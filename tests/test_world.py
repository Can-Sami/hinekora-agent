from hinekora_agent.session import read_ticks
from hinekora_agent.world import World

from .conftest import ORE


def _world(session) -> World:
    world = World()
    world.put_chunk(next(read_ticks(session))["ev"][0])
    return world


def test_blocks_come_back_where_the_chunk_put_them(session):
    world = _world(session)
    assert world.names[world.block(*ORE)] == "minecraft:infested_cobblestone"
    assert world.names[world.block(5, 64, 9)] == "minecraft:stone"
    assert world.names[world.block(5, 50, 9)] == "minecraft:stone"  # the one-entry section
    assert world.block(5, 66, 9) == 0


def test_cube_spans_sections_and_unloaded_space(session):
    world = _world(session)
    cube = world.cube(0, 65, 0, 4)  # reaches x<0 and z<0, which were never loaded
    assert cube.shape == (9, 9, 9)
    assert cube[4 + 0, 4 + ORE[2], 4 + ORE[0]] == world.block(*ORE)
    assert cube[4 - 1, 4, 4] == world.block(0, 64, 0) != 0
    assert cube[4 - 2, 4, 4] == world.block(0, 63, 0) != 0
    assert (cube[:, :, :4] == 0).all()


def test_block_change_is_applied(session):
    world = _world(session)
    world.set_block(*ORE, "minecraft:bedrock")
    world.set_block(3, 50, 3, "minecraft:glass[x=y]")  # inside the one-entry section
    world.set_block(999, 65, 999, "minecraft:stone")  # no such chunk: ignored
    assert world.names[world.block(*ORE)] == "minecraft:bedrock"
    assert world.names[world.block(3, 50, 3)] == "minecraft:glass"
    assert world.names[world.block(4, 50, 3)] == "minecraft:stone"
    assert world.air()[0] and not world.air()[world.block(*ORE)]
