import json
import socket
import threading

from hinekora_agent import features
from hinekora_agent.live import Live, Picker, block_names, load_policy, serve
from hinekora_agent.session import read_ticks
from hinekora_agent.train import Run, train
from hinekora_agent.world import World

from .conftest import ORE, _chunk, _tick


def _checkpoint(session, tmp_path):
    features.extract(session, tmp_path / "features" / session.name)
    train(Run(tmp_path / "features", tmp_path / "run", steps=1, batch=2, length=32, stride=16, overfit=4, threads=1))
    return tmp_path / "run" / "policy.pt"


def test_picker_goes_for_the_wanted_block_in_view_until_it_is_gone():
    world = World()
    world.put_chunk(_chunk())
    picker = Picker(block_names(["tungsten"]))
    first = picker.pick(world, _tick(0))
    assert first.pos == ORE and first.kind == "minecraft:infested_cobblestone" and picker.seen
    assert picker.pick(world, _tick(1)) is first  # the same goal, not a new one each tick
    world.set_block(*ORE, "minecraft:bedrock")
    assert picker.pick(world, _tick(2)) is None
    assert Picker(("minecraft:diamond_ore",)).pick(world, _tick(0)) is None
    gems = block_names(["gemstone"])
    assert len(gems) == 32 and "minecraft:light_blue_stained_glass_pane" in gems


def test_live_answers_every_tick_and_waits_for_the_world_first(session, tmp_path):
    policy, vocab = load_policy(_checkpoint(session, tmp_path))
    live = Live(policy, vocab, block_names(["tungsten"]), 24.0, seed=0)
    replies = [live.step(tick) for tick in read_ticks(session)]
    assert all(reply["keys"] == [] and reply["yaw"] == 0.0 for reply in replies[:20])
    assert replies[25]["goal"] == list(ORE) and replies[40]["goal"] is None  # mined at tick 30
    assert all(abs(r["yaw"]) <= 60 and abs(r["pitch"]) <= 30 and 0 <= r["slot"] < 9 for r in replies[20:])
    assert live.step({"t": 99, "ev": []})["keys"] == []  # no player: nothing is pressed


def test_served_over_a_socket(session, tmp_path):
    checkpoint = _checkpoint(session, tmp_path)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    up = threading.Event()
    threading.Thread(target=serve, args=(checkpoint, ["tungsten"], port, 0.0, up.set), daemon=True).start()
    assert up.wait(10)
    with socket.create_connection(("127.0.0.1", port)) as game, game.makefile("rwb") as stream:
        stream.write(b'{"hello": 1, "entityRadius": 12.0}\n')
        for tick in list(read_ticks(session))[:25]:
            stream.write(json.dumps(tick).encode() + b"\n")
            stream.flush()
            reply = json.loads(stream.readline())
        assert set(reply) == {"keys", "slot", "yaw", "pitch", "goal"} and reply["goal"] == list(ORE)
