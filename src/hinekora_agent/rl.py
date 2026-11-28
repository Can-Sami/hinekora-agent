"""Learning from the policy's own play in the simulator, without leaving the player's way of playing.

The policy plays each start several times, with its keys and camera drawn rather than taken at their
likeliest, so no two tries are the same. Every tick of every try is then worth what followed it: the
blocks broken soon after, against what the other tries from that start got at the same moment. The
policy is trained on those ticks, the better ones counting for more, together with the player's own
recordings counting as always. The recordings are what keep it playing like the player; the tries
are where it learns what the recordings cannot show, how to get out of a spot the player was never in.

A snapshot is a start without its recording: the blocks around the player and a few plain ticks.
No chat, no names, no entities, so it can be played on a machine the recordings never go to.
"""

import argparse
import dataclasses
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np
import torch

from .actions import KEYS, PITCH_MAX, YAW_MAX, to_bin
from .dataset import Windows, archetypes, cache_for, load_session, windows
from .features import OBSERVATION, Extractor
from .labels import BREAK
from .live import ALONE, WARM_UP, Decode, Live, load_policy, teleporter
from .model import Config, Policy
from .session import find_sessions, load_meta, read_ticks
from .sim import LEAD, WARP_RANGE, Player, Sim, find_starts
from .train import WEIGHTS, losses, suit

CHUNKS = 4  # chunks each way of the player kept in a snapshot: further than a try gets, plus what it sees
PLAIN = ("t", "p", "v", "r", "og", "spr", "snk", "slot", "hc", "vc", "wet", "hurt", "km", "dig")
EVENTS = ("blk", "brk", "hotbar", "hp", "screen")
DISCOUNT = 0.97  # a block broken a second and a half on counts half
_loaded: dict[str, tuple[Policy, dict]] = {}


def _plain(tick: dict) -> dict:
    """The tick with nothing in it that names anyone or says anything."""
    out = {key: tick[key] for key in PLAIN if key in tick}
    look = tick.get("look")
    if look and "b" in look:
        out["look"] = look
    out["ev"] = [event for event in tick.get("ev", ()) if event["k"] in EVENTS]
    return out


def _crop(base: Extractor, pos) -> Extractor:
    """A copy of the extractor that knows only the world near `pos`, and nobody in it."""
    out = Extractor(base.entity_range)
    world, cx, cz = base.world, int(pos[0]) >> 4, int(pos[2]) >> 4
    near = [key for key in world._columns if abs(key[0] - cx) <= CHUNKS and abs(key[1] - cz) <= CHUNKS]
    out.world.names, out.world._ids = list(world.names), dict(world._ids)
    out.world._columns = {key: {y: s.copy() if isinstance(s, np.ndarray) else s for y, s in world._columns[key].items()}
                          for key in near}  # fmt: skip
    out.world._panes = {key: dict(world._panes.get(key, {})) for key in near}
    out.items = dict(base.items)
    state = base.state
    out.state.hotbar, out.state.hp, out.state.stages = state.hotbar, state.hp, dict(state.stages)
    return out


def save(snap: dict, path: Path) -> None:
    """A snapshot as arrays and JSON, so reading one back runs nothing."""
    extractor = snap["extractor"]
    world, state = extractor.world, extractor.state
    where, sections, whole = [], [], []
    for (cx, cz), column in world._columns.items():
        for y, section in column.items():
            if isinstance(section, np.ndarray):
                where.append((cx, cz, y))
                sections.append(section)
            else:
                whole.append((cx, cz, y, int(section)))
    plain = {key: value for key, value in snap.items() if key != "extractor"} | {
        "names": world.names, "items": list(extractor.items), "entity_range": extractor.entity_range,
        "hotbar": list(state.hotbar), "hp": state.hp, "stages": [[*pos, stage] for pos, stage in state.stages.items()],
        "whole": whole, "panes": [[*pos, reach] for panes in world._panes.values() for pos, reach in panes.items()],
    }  # fmt: skip
    np.savez_compressed(path, plain=np.array(json.dumps(plain)), where=np.array(where, dtype=np.int32).reshape(-1, 3),
                        sections=np.array(sections, dtype=np.uint16).reshape(-1, 16, 16, 16))  # fmt: skip


def load(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        snap, where, sections = json.loads(str(data["plain"])), data["where"], data["sections"]
    extractor = Extractor(snap.pop("entity_range"))
    world, state = extractor.world, extractor.state
    world.names = snap.pop("names")
    world._ids = {name: index for index, name in enumerate(world.names)}
    for (cx, cz, y), section in zip(where.tolist(), sections, strict=True):
        world._columns.setdefault((cx, cz), {})[y] = section.copy()
    for cx, cz, y, block in snap.pop("whole"):
        world._columns.setdefault((cx, cz), {})[y] = block
    for x, y, z, reach in snap.pop("panes"):
        world._panes.setdefault((x >> 4, z >> 4), {})[(x, y, z)] = reach
    extractor.items = {name: index for index, name in enumerate(snap.pop("items"))}
    state.hotbar, state.hp = tuple(snap.pop("hotbar")), snap.pop("hp")
    state.stages = {(x, y, z): stage for x, y, z, stage in snap.pop("stages")}
    return snap | {"kinds": tuple(snap["kinds"]), "extractor": extractor}


def snapshot(recordings: Path, out: Path, ticks: int, held_out: bool, every: int = 1) -> int:
    """Writes one file per start under `out`; returns how many."""
    out.mkdir(parents=True, exist_ok=True)
    count = 0
    for session in find_sessions(recordings):
        waiting = find_starts(session, ticks, every, held_out=held_out)
        if not waiting:
            continue
        base = Extractor(float(load_meta(session).get("sampling", {}).get("entityRadius", 24.0)))
        open_: list[dict] = []
        pos = None
        for index, tick in enumerate(read_ticks(session)):
            base.apply(tick)
            pos = tick.get("p", pos)
            for snap in open_:
                snap["lead"].append(_plain(tick))
            if waiting and index == waiting[0].tick - LEAD:
                start = waiting.pop(0)
                if pos is not None:
                    open_.append({"session": session.name, "start": start.tick, "kinds": start.kinds,
                                  "human_broken": start.human_broken, "break_ticks": start.break_ticks,
                                  "extractor": _crop(base, pos), "lead": []})  # fmt: skip
            if open_ and index == open_[0]["start"]:
                snap = open_.pop(0)
                if "p" in tick:
                    save(snap, out / f"{snap['session']}-{snap['start']}.npz")
                    count += 1
            if not waiting and not open_:
                break
    return count


def play(snap: dict, policy: Policy, vocab: dict, decode: Decode, seed: int, ticks: int) -> dict:
    """One try from a snapshot. Arrays as a loaded session has them, one row a tick, and the blocks each
    tick's input went on to break."""
    extractor = snap["extractor"]
    live = Live(policy, vocab, tuple(snap["kinds"]), extractor.entity_range, decode, seed)
    live.extractor = extractor
    for line in snap["lead"]:
        live.step(line)
    live.ticks = max(live.ticks, WARM_UP)
    tick = snap["lead"][-1]
    player = Player(np.array(tick["p"], dtype=np.float64), *tick["r"], slot=tick.get("slot", 0))
    warp_slot, reach = teleporter(extractor)
    sim = Sim(extractor.world, player, tuple(snap["kinds"]), 0.36, snap["break_ticks"],
              warp_slot, reach or WARP_RANGE)  # fmt: skip
    action = {"keys": [], "yaw": 0.0, "pitch": 0.0}
    seen: dict[str, list] = {key: [] for key in OBSERVATION}
    did: dict[str, list] = {"keys": [], "slot": [], "yaw": [], "pitch": []}
    reward, on_goal = [], 0
    for _ in range(ticks):
        before = sim.broken
        line = sim.tick(action)
        if did["keys"]:
            reward.append(sim.broken - before)  # what the last input did
        action = live.step(line)
        block = live.sequencer.block
        on_goal += bool(block and line.get("look", {}).get("b") == list(block))
        for key in OBSERVATION:
            seen[key].append(live.seen[key][0, 0].numpy())
        did["keys"].append([key in action["keys"] for key in KEYS])
        did["slot"].append(action.get("slot", player.slot))
        did["yaw"].append(action["yaw"])
        did["pitch"].append(action["pitch"])
    reward.append(0)
    arrays = {key: np.stack(value) for key, value in seen.items()}
    for key, value in arrays.items():
        if value.dtype == np.int64:
            arrays[key] = value.astype(np.uint8)  # vocabulary indices and commands
    arrays |= {
        "act_keys": np.array(did["keys"], dtype=bool), "act_slot": np.array(did["slot"], dtype=np.uint8),
        "act_yaw_bin": to_bin(np.array(did["yaw"]), YAW_MAX),
        "act_pitch_bin": to_bin(np.array(did["pitch"]), PITCH_MAX),
        "valid": np.ones(ticks, dtype=bool), "cam_valid": np.ones(ticks, dtype=bool),
        "episode": np.zeros(ticks, dtype=np.int32), "reward": np.array(reward, dtype=np.float32),
    }  # fmt: skip
    return {"arrays": arrays, "broken": sim.broken, "human_broken": snap["human_broken"], "on_goal": on_goal,
            "name": f"{snap['session']}-{snap['start']}"}  # fmt: skip


def _try(job: tuple) -> dict:
    path, checkpoint, decode, seed, ticks, keep = job
    torch.set_num_threads(1)
    if checkpoint not in _loaded:
        _loaded.clear()
        _loaded[checkpoint] = load_policy(Path(checkpoint))
    result = play(load(Path(path)), *_loaded[checkpoint], decode, seed, ticks)
    if not keep:
        del result["arrays"]
    return result


def tries(pool, snaps: list[Path], checkpoint: Path, decodes: list[Decode], ticks: int,
          keep: bool = True) -> list[dict]:  # fmt: skip
    """Every snapshot once per decode, each with its own luck."""
    jobs = [(str(path), str(checkpoint), decode, number, ticks, keep)
            for path in snaps for number, decode in enumerate(decodes)]  # fmt: skip
    return pool.map(_try, jobs, chunksize=1)


def worth(results: list[dict], sharp: float, top: float, floor: float = -np.inf) -> None:
    """Gives every tick of every try its weight: what followed it, against the other tries from the same
    start at the same moment. `sharp` is how much a better try counts for more, `top` the most any tick may."""
    by_start: dict[str, list[dict]] = {}
    for result in results:
        reward = result["arrays"]["reward"]
        after = np.zeros(len(reward) + 1, dtype=np.float32)
        for index in range(len(reward) - 1, -1, -1):
            after[index] = reward[index] + DISCOUNT * after[index + 1]
        result["after"] = after[:-1]
        by_start.setdefault(result["name"], []).append(result)
    gains = []
    for group in by_start.values():
        usual = np.mean([result["after"] for result in group], axis=0)
        for result in group:
            result["gain"] = result["after"] - usual
            gains.append(result["gain"])
    spread = float(np.concatenate(gains).std()) or 1.0
    for result in results:
        better = result["gain"] / spread
        weight = np.clip(np.exp(sharp * better), 0.0, top) * (better >= floor)  # under the floor: not learnt from
        result["arrays"]["weight"] = weight.astype(np.float32)


def teach(results: list[dict], share: float) -> None:
    """The other way to learn from a try: not from how it went, but from being told. On every tick the policy
    was to mine a block that could be hit and had the crosshair somewhere else, the input to learn is a turn
    towards the part of the block that shows, `share` of the way a tick, with the drill held down. Those are
    the ticks it sits through in a spot the player never stayed in; no other tick of the try is learnt from."""
    for result in results:
        arrays = result["arrays"]
        aim = arrays["aim"]
        off = (arrays["goal_type"] == BREAK) & (aim[:, 4] > 0.5) & (arrays["look"][:, 3] < 0.5)
        turn, tilt = aim[:, 0] * 45.0, aim[:, 1] * 45.0
        off &= np.hypot(turn, tilt) > 1.0
        arrays["act_yaw_bin"] = np.where(off, to_bin(share * turn, YAW_MAX), arrays["act_yaw_bin"])
        arrays["act_pitch_bin"] = np.where(off, to_bin(share * tilt, PITCH_MAX), arrays["act_pitch_bin"])
        arrays["act_keys"][off, KEYS.index("attack")] = True
        arrays["weight"] = off.astype(np.float32)
        result["taught"] = int(off.sum())


def improve(args) -> None:
    device = torch.device(args.device)
    saved = torch.load(args.start, map_location="cpu", weights_only=True)
    vocab, config = saved["vocab"], Config(**saved["config"])
    sprint = vocab.get("sprint", "learnt") == "learnt"  # as the start was trained
    skip = () if sprint else (KEYS.index("sprint"),)
    # before the GPU is touched: the workers play on CPU. Windows has no fork; a worker loads the checkpoint itself
    start = "fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn"
    pool = multiprocessing.get_context(start).Pool(args.workers)
    policy = Policy(config)
    policy.load_state_dict(saved["model"])
    policy.to(device)
    cache = cache_for(args.cache, vocab) if args.cache else None
    human = [load_session(folder.parent, vocab, cache)
             for folder in sorted(found for root in args.features for found in root.glob("*/features.npz"))]
    for arrays in human:
        suit(arrays, False, config.interface >= 2, args.settle or vocab.get("settle", 0), sprint)
        arrays["weight"] = np.ones(len(arrays["valid"]), dtype=np.float32)
    learn = [w for w in windows(human, 128, 64) if not w.validation]
    train_snaps = sorted(args.snapshots.glob("train/*.npz"))
    test_snaps = sorted(args.snapshots.glob("test/*.npz"))
    skip = max(len(train_snaps) // args.starts, 1) if args.starts else 1  # each round takes other starts
    explore = [Decode(camera=camera, temperature=args.temperature, hold=0.8, sharpen=args.sharpen, **ALONE)
               for camera in args.cameras for _ in range(args.tries)]  # fmt: skip
    if args.teach:
        explore = [Decode(**ALONE)] * args.tries  # left alone: the ticks it stalls on are the ones to teach
    optimiser = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=0.01)
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / "round-0.pt"
    torch.save(saved, checkpoint)
    rng = torch.Generator().manual_seed(args.seed)
    started = time.time()

    def report(name: str, results: list[dict]) -> dict:
        line = {"round": name, "tries": len(results),
                "broken": round(float(np.mean([r["broken"] for r in results])), 2),
                "human": round(float(np.mean([r["human_broken"] for r in results])), 2),
                "on_goal": round(float(np.mean([r["on_goal"] for r in results])), 1),
                "seconds": round(time.time() - started)}  # fmt: skip
        print(json.dumps(line), flush=True)
        return line

    with pool:
        report("test 0", tries(pool, test_snaps, checkpoint, [Decode()], args.ticks, keep=False))
        for number in range(1, args.rounds + 1):
            results = tries(pool, train_snaps[number % skip :: skip], checkpoint, explore, args.ticks)
            report(f"tries {number}", results)
            if args.teach:
                teach(results, args.teach)
                results = [result for result in results if result["taught"]]
            else:
                worth(results, args.sharp, args.top, args.floor)
            own = [result["arrays"] for result in results]
            sessions = human + own
            chosen = learn + [dataclasses.replace(w, session=w.session + len(human)) for w in windows(own, 128, 64)
                              if own[w.session]["weight"][w.start : w.stop].any()]  # fmt: skip
            hide = args.hide if config.interface >= 2 else 0.0
            data = Windows(sessions, chosen, 128, config.horizon, hide, archetypes(vocab), args.seed + number,
                           0.5 if config.interface >= 2 else 0.0)  # fmt: skip
            # loader workers are forked where that exists; a spawned one would be handed every session again
            loader = torch.utils.data.DataLoader(data, batch_size=args.batch, shuffle=True, generator=rng,
                                                 num_workers=4 if start == "fork" else 0)  # fmt: skip
            policy.train()
            step, total = 0, 0.0
            while step < args.steps:
                for raw in loader:
                    item = {k: v.to(device) for k, v in raw.items()}
                    parts = losses(policy(item)[0], item, 4.0, skip)
                    loss = sum(WEIGHTS[k] * v for k, v in parts.items())
                    optimiser.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                    optimiser.step()
                    step, total = step + 1, total + loss.item()
                    if step >= args.steps:
                        break
            policy.eval()
            checkpoint = args.out / f"round-{number}.pt"
            state = {key: value.cpu() for key, value in policy.state_dict().items()}
            torch.save({"model": state, "config": config.to_dict(), "vocab": vocab, "steps": number}, checkpoint)
            print(json.dumps({"round": number, "loss": round(total / max(step, 1), 3), "windows": len(chosen),
                              "own": len(chosen) - len(learn)}), flush=True)  # fmt: skip
            report(f"test {number}", tries(pool, test_snaps, checkpoint, [Decode()], args.ticks, keep=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    snap = commands.add_parser("snapshot", help="recordings -> starts that can be played without them")
    snap.add_argument("--recordings", type=Path, default=Path.home() / "hinekora-data/recordings")
    snap.add_argument("--out", type=Path, required=True)
    snap.add_argument("--ticks", type=int, default=400)
    better = commands.add_parser("improve", help="rounds of play and training from a checkpoint")
    better.add_argument("--start", type=Path, required=True)
    better.add_argument("--snapshots", type=Path, required=True)
    better.add_argument("--features", type=Path, required=True, action="append",
                        help="a folder of extracted sessions; repeatable")
    better.add_argument("--out", type=Path, required=True)
    better.add_argument("--rounds", type=int, default=5)
    better.add_argument("--steps", type=int, default=600)
    better.add_argument("--batch", type=int, default=16)
    better.add_argument("--lr", type=float, default=1e-4)
    better.add_argument("--tries", type=int, default=2, help="per start and camera")
    better.add_argument("--cameras", nargs="+", default=["mean", "flow"])
    better.add_argument("--temperature", type=float, default=0.7)
    better.add_argument("--sharp", type=float, default=1.0)
    better.add_argument("--top", type=float, default=5.0)
    better.add_argument("--teach", type=float, default=0.0,
                        help="learn turns towards a block it should be on, this share of the way a tick")
    better.add_argument("--floor", type=float, default=-1e9, help="only ticks this many spreads above the usual")
    better.add_argument("--sharpen", type=float, default=1.5, help="of the keys while trying")
    better.add_argument("--starts", type=int, default=0, help="use about this many of the training starts")
    better.add_argument("--ticks", type=int, default=400)
    better.add_argument("--hide", type=float, default=0.5, help="share of windows with names hidden (interface 2)")
    better.add_argument("--settle", type=int, default=0, help="as `hka train --settle`, if the start does not say")
    better.add_argument("--cache", type=Path, help="as `hka train --cache`")
    better.add_argument("--workers", type=int, default=20)
    better.add_argument("--device", default="cuda")
    better.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.command == "snapshot":
        for name, held_out in (("test", True), ("train", False)):
            print(name, snapshot(args.recordings, args.out / name, args.ticks, held_out), flush=True)
    else:
        improve(args)


if __name__ == "__main__":
    main()
