import numpy as np

from hinekora_agent.plan import Ground, carrot

AIR = np.array([True, False])  # block 0 is air, 1 is stone


def _room() -> np.ndarray:
    cube = np.zeros((9, 9, 9), dtype=np.uint16)
    cube[2] = 1  # a floor at y=2, so feet are at y=3
    return cube


def test_a_path_goes_round_a_wall_and_over_a_step():
    cube = _room()
    cube[3:6, 1:7, 4] = 1  # a wall across the room with a gap at z=7
    goals = np.zeros(cube.shape, dtype=bool)
    goals[3, 2, 6] = True
    way = Ground(cube, AIR).path((3, 2, 2), goals)
    assert way[0] == (3, 2, 2) and way[-1] == (3, 2, 6) and (3, 7, 4) in way
    assert all(abs(a[1] - b[1]) + abs(a[2] - b[2]) == 1 for a, b in zip(way, way[1:], strict=False))

    cube = _room()
    cube[3, :, 4:] = 1  # the far half is one block higher
    goals = np.zeros(cube.shape, dtype=bool)
    goals[4, 2, 6] = True
    way = Ground(cube, AIR).path((3, 2, 2), goals)
    assert way[-1] == (4, 2, 6) and (4, 2, 4) in way  # stepped up
    assert Ground(cube, AIR).path((4, 2, 6), goals & False) == []


def test_no_path_through_a_closed_wall_or_up_two_blocks():
    cube = _room()
    cube[3:8, :, 4] = 1
    goals = np.zeros(cube.shape, dtype=bool)
    goals[3, 2, 6] = True
    assert Ground(cube, AIR).path((3, 2, 2), goals) == []
    cube = _room()
    cube[3:5, :, 4:] = 1  # two blocks up: too high to jump, fine to drop from
    goals = np.zeros(cube.shape, dtype=bool)
    goals[5, 2, 6] = True
    assert Ground(cube, AIR).path((3, 2, 2), goals) == []
    down = np.zeros(cube.shape, dtype=bool)
    down[3, 2, 2] = True
    assert Ground(cube, AIR).path((5, 2, 6), down)[-1] == (3, 2, 2)


def test_the_carrot_stays_a_fixed_distance_ahead_and_stops_at_the_end():
    way = [np.array([0.5, 3.0, z + 0.5]) for z in range(20)]
    progress, point = carrot(way, np.array([0.5, 3.0, 4.4]), 0, 6.0)
    assert progress == 4 and point[2] == 10.5
    assert carrot(way, np.array([0.5, 3.0, 17.0]), progress + 8, 6.0)[1][2] == 19.5


def test_ways_to_several_blocks_share_one_flood_and_the_nearest_goal_wins():
    ground = Ground(_room(), AIR)
    floods = []
    step = ground._step
    ground._step = lambda *part: floods.append(1) or step(*part)
    near, far, none = (np.zeros((9, 9, 9), dtype=bool) for _ in range(3))
    near[3, 2, 4] = far[3, 6, 6] = True
    assert ground.path((3, 2, 2), far)[-1] == (3, 6, 6)
    spent = len(floods)
    assert ground.path((3, 2, 2), near | far)[-1] == (3, 2, 4)
    assert ground.path((3, 2, 2), none) == []
    assert len(floods) == spent  # the later ways cost no new search
    assert ground.path((3, 3, 2), near)[0] == (3, 3, 2) and len(floods) > spent  # another start is a new one


def test_the_flood_worked_out_box_by_box_is_the_flood_over_the_whole_cube():
    rng = np.random.default_rng(0)
    for _ in range(4):  # hills: every column one to five blocks high, with a few blocks hanging over them
        tall = rng.integers(1, 6, (21, 21))
        cube = (np.arange(21)[:, None, None] < tall[None]).astype(np.uint16)
        cube[8:] = rng.random((13, 21, 21)) < 0.05
        ground = Ground(cube, AIR)
        start = (int(tall[10, 10]), 10, 10)
        whole = np.full(cube.shape, -1, dtype=np.int32)  # the same search, a step over the whole cube each time
        whole[start] = 0
        frontier = np.zeros(cube.shape, dtype=bool)
        frontier[start] = True
        for count in range(1, 97):
            frontier = ground._step(frontier) & (whole < 0)
            if not frontier.any():
                break
            whole[frontier] = count
        assert (ground.steps(start) == whole).all() and (whole > 0).sum() > 20


def test_the_carrot_stops_at_the_corner_when_told_what_is_in_a_straight_line():
    way = [np.array([0.5, 65.0, z + 0.5]) for z in range(5)] + [np.array([x + 0.5, 65.0, 4.5]) for x in range(1, 8)]
    pos = np.array([0.5, 65.0, 0.5])
    assert carrot(way, pos, 0, 6.0)[1][0] == 5.5  # six blocks off, round the corner
    along_z = lambda point: point[0] == 0.5  # noqa: E731
    assert carrot(way, pos, 0, 6.0, along_z)[1].tolist() == [0.5, 65.0, 4.5]  # the corner itself
    assert carrot(way, pos, 0, 6.0, lambda point: False)[1].tolist() == [0.5, 65.0, 1.5]  # the next step at least
