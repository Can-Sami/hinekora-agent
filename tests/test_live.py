import base64
import json
import socket
import threading

import numpy as np
import torch

from hinekora_agent import features, labels, live
from hinekora_agent.live import Decode, Live, Sequencer, block_names, load_policy, serve
from hinekora_agent.session import read_ticks
from hinekora_agent.train import Run, train
from hinekora_agent.world import World

from .conftest import ORE, _chunk, _tick


def _checkpoint(session, tmp_path):
    features.extract(session, tmp_path / "features" / session.name)
    train(Run(tmp_path / "features", tmp_path / "run", steps=1, batch=2, length=32, stride=16, overfit=4, threads=1))
    return tmp_path / "run" / "policy.pt"


def _far_chunk() -> dict:
    """The conftest floor, with the ore moved to the far end of the chunk and a wall between."""
    cells = bytearray(4096)
    for i in range(256):
        cells[i] = 1
    for y in (1, 2, 3):
        for x in range(0, 14):
            cells[y * 256 + 8 * 16 + x] = 1  # a wall at z=8 with a gap at x=14, 15
    cells[256 + 13 * 16 + 2] = 2  # the ore at (2, 65, 13)
    palette = ["minecraft:air", "minecraft:stone", "minecraft:infested_cobblestone"]
    section = {"y": 4, "pal": palette, "w": 1, "idx": base64.b64encode(bytes(cells)).decode()}
    return {"k": "chunk", "x": 0, "z": 0, "s": [section, {"y": 3, "pal": ["minecraft:stone"]}]}


def test_sequencer_breaks_what_is_in_reach_and_walks_round_a_wall_to_what_is_not():
    world = World()
    world.put_chunk(_chunk())
    sequencer = Sequencer(block_names(["tungsten"]))
    goal = sequencer.goal(world, _tick(0))
    assert goal.command == labels.BREAK and goal.block == ORE and goal.kind == "minecraft:infested_cobblestone"
    world.set_block(*ORE, "minecraft:bedrock")
    idle = sequencer.goal(world, _tick(1))
    assert idle.command == labels.GO and idle.point == (0.5, 65.0, 0.5) and sequencer.mined == 1  # stay put
    assert Sequencer(("minecraft:diamond_ore",)).goal(world, _tick(0)).command == labels.GO

    world = World()
    world.put_chunk(_far_chunk())
    sequencer = Sequencer(block_names(["tungsten"]))
    goal = sequencer.goal(world, _tick(0, p=[2.5, 65.0, 2.5]))
    assert goal.command == labels.GO and len(sequencer.way) > 12  # further than the 11 blocks straight there
    assert any(point[0] > 14 for point in sequencer.way)  # through the gap
    near = sequencer.goal(world, _tick(1, p=[2.5, 65.0, 10.5]))
    assert near.command == labels.BREAK and near.block == (2, 65, 13)


def test_live_answers_every_tick_and_waits_for_the_world_first(session, tmp_path):
    policy, vocab = load_policy(_checkpoint(session, tmp_path))
    live = Live(policy, vocab, block_names(["tungsten"]), 24.0, seed=0)
    replies = [live.step(tick) for tick in read_ticks(session)]
    assert all(reply["keys"] == [] and reply["yaw"] == 0.0 for reply in replies[:20])
    assert replies[25]["goal"] == [labels.BREAK, 0.5, 65.5, 3.5]
    assert replies[40]["goal"] == [labels.GO, 0.5, 65.0, 0.5]  # mined at tick 30, nothing left: stay put
    assert all(abs(r["yaw"]) <= 60 and abs(r["pitch"]) <= 30 and 0 <= r["slot"] < 9 for r in replies[20:])
    assert live.step({"t": 99, "ev": []})["keys"] == []  # no player: nothing is pressed


def test_served_over_a_socket(session, tmp_path):
    checkpoint = _checkpoint(session, tmp_path)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    up = threading.Event()
    args = (checkpoint, ["glacite"], port, Decode(camera="mode"), up.set)
    threading.Thread(target=serve, args=args, daemon=True).start()
    assert up.wait(10)
    with socket.create_connection(("127.0.0.1", port)) as game, game.makefile("rwb") as stream:
        stream.write(b'{"hello": 1, "entityRadius": 12.0, "kinds": ["tungsten"]}\n')
        for tick in list(read_ticks(session))[:25]:
            stream.write(json.dumps(tick).encode() + b"\n")
            stream.flush()
            reply = json.loads(stream.readline())
        assert set(reply) == {"keys", "slot", "yaw", "pitch", "goal"} and reply["goal"][0] == labels.BREAK


class _Game:
    """Stands in for the socket: the lines the game sends, and what was answered."""

    def __init__(self, lines: list[dict]) -> None:
        self.lines = iter(json.dumps(line).encode() + b"\n" for line in lines)
        self.answers: list[dict] = []

    def readline(self) -> bytes:
        return next(self.lines, b"")

    def __iter__(self):
        return self.lines

    def write(self, line: bytes) -> None:
        self.answers.append(json.loads(line))

    def flush(self) -> None:
        pass


def test_what_the_game_says_to_go_for_is_what_is_gone_for(session, tmp_path):
    policy, vocab = load_policy(_checkpoint(session, tmp_path))
    ticks = list(read_ticks(session))[:25]

    def last_command(hello: dict) -> int:
        game = _Game([hello, *ticks])
        live._play(game, policy, vocab, ["glacite"], Decode())
        return game.answers[-1]["goal"][0]

    assert last_command({"hello": 1, "kinds": ["tungsten"]}) == labels.BREAK  # the ore of the session is tungsten
    assert last_command({"hello": 1, "kinds": ["minecraft:infested_cobblestone"]}) == labels.BREAK  # by block id
    assert last_command({"hello": 1}) == labels.GO  # a game that does not say: --kind, and there is no glacite
    assert last_command({"hello": 1, "kinds": [], "mobs": ["zombie"]}) == labels.GO  # told to mine nothing


def test_flow_keeps_a_turn_to_one_side_where_sampling_shakes(session, tmp_path):
    policy, vocab = load_policy(_checkpoint(session, tmp_path))
    unsure = torch.zeros(21)  # every turn as likely as any other

    def turns(decode: Decode) -> np.ndarray:
        live = Live(policy, vocab, block_names(["tungsten"]), 24.0, decode, seed=0)
        return np.array([live._turn("yaw", unsure, 60.0) for _ in range(400)])

    def flips(turn: np.ndarray) -> float:
        return float((np.sign(turn[1:]) * np.sign(turn[:-1]) < 0).mean())

    flow, sample = turns(Decode("flow", temperature=1.0, hold=0.9)), turns(Decode("sample", temperature=1.0))
    assert flips(flow) < 0.2 < flips(sample)
    assert np.abs(flow).max() <= 60 and (flow > 0).any() and (flow < 0).any()


def test_sequencer_teleports_down_a_long_open_way_and_plans_again_where_it_lands():
    cells = bytearray(4096)
    for i in range(256):
        cells[i] = 1
    floor = {"y": 4, "pal": ["minecraft:air", "minecraft:stone"], "w": 1}
    floor["idx"] = base64.b64encode(bytes(cells)).decode()
    world = World()
    for z in (0, 1):
        world.put_chunk({"k": "chunk", "x": 0, "z": z, "s": [floor, {"y": 3, "pal": ["minecraft:stone"]}]})
    world.set_block(8, 65, 24, "minecraft:clay")
    sequencer = Sequencer(block_names(["tungsten"]))
    walk = sequencer.goal(world, _tick(0, p=[8.5, 65.0, 2.5]))
    assert walk.command == labels.GO and len(sequencer.way) > 14  # nothing to teleport with
    sequencer.can_warp = True
    warp = sequencer.goal(world, _tick(1, p=[8.5, 65.0, 2.5]))
    assert warp.command == labels.WARP and warp.point == (8.5, 65.0, 13.5)  # twelve blocks from the eye, no further
    assert sequencer.goal(world, _tick(2, p=[8.5, 65.0, 3.0])).point == warp.point  # it stays the goal
    landed = sequencer.goal(world, _tick(3, p=[8.5, 65.0, 13.5]))
    assert sequencer.warps == 1 and landed.command == labels.GO  # seven blocks left: walked

    stuck = Sequencer(block_names(["tungsten"]))
    stuck.can_warp = True
    goals = [stuck.goal(world, _tick(t, p=[8.5, 65.0, 2.5])) for t in range(60)]
    assert goals[30].command == labels.WARP and goals[-1].command == labels.GO  # given up on: walk
