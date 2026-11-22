"""hka extract | train | serve | sim"""

import argparse
from pathlib import Path

DATA = Path.home() / "hinekora-data"


def main() -> None:
    parser = argparse.ArgumentParser(prog="hka", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    extract = commands.add_parser("extract", help="recordings -> feature arrays (skips sessions already done)")
    extract.add_argument("--recordings", type=Path, default=DATA / "recordings")
    extract.add_argument("--features", type=Path, default=DATA / "features")
    extract.add_argument("--force", action="store_true", help="extract again even if present")

    train = commands.add_parser("train", help="feature arrays -> policy.pt and metrics.json")
    train.add_argument("--features", type=Path, default=DATA / "features")
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--steps", type=int, default=2000)
    train.add_argument("--batch", type=int, default=16)
    train.add_argument("--hidden", type=int, default=256)
    train.add_argument("--eval-every", type=int, default=0, metavar="STEPS")
    train.add_argument("--lr", type=float, default=3e-4)
    train.add_argument("--change-weight", type=float, default=4.0, help="weight of ticks where a key changes")
    train.add_argument("--keep-all", action="store_true", help="also keep a checkpoint from every check")
    train.add_argument("--no-aim", action="store_true", help="without the crosshair's distance from the block to mine")
    train.add_argument("--free", action="store_true",
                       help="no teleport command: the policy is told where the walk is heading and chooses")
    train.add_argument("--shaped-blocks", action="store_true",
                       help="a vocabulary entry per shape of a block (snow layers, lower slabs), not one per id")
    train.add_argument("--blind", action="store_true", help="hide the player's own velocity, sprint and sneak")
    train.add_argument("--overfit", type=int, default=0, metavar="WINDOWS")
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--device", default="auto")
    train.add_argument("--threads", type=int, default=4)

    serve = commands.add_parser("serve", help="play: answer the mod's Agent feature with the policy's inputs")
    serve.add_argument("--run", type=Path, required=True, help="a training output folder, or a policy.pt")
    serve.add_argument("--kind", action="append", metavar="NAME",
                       help="what to mine when the game does not say: tungsten (default), umber, glacite, "
                            "gemstone or a block id; repeatable")  # fmt: skip
    serve.add_argument("--port", type=int, default=25599)
    serve.add_argument("--camera", default="mean", choices=("mean", "flow", "sample"),
                       help="mean: steady and the most accurate; flow: flicks like the recordings, mines less")
    serve.add_argument("--temperature", type=float, default=0.7)
    serve.add_argument("--hold", type=float, default=0.8)

    sim = commands.add_parser("sim", help="let a checkpoint play the simulator from held-out moments of the recordings")
    sim.add_argument("--run", type=Path, required=True)
    sim.add_argument("--recordings", type=Path, default=DATA / "recordings")
    sim.add_argument("--ticks", type=int, default=600)
    sim.add_argument("--every", type=int, default=4, help="take every n-th possible start")
    sim.add_argument("--camera", default="mean", choices=("sample", "mean", "mode", "flow", "ensemble"))
    sim.add_argument("--hold", type=float, default=0.8)
    sim.add_argument("--temperature", type=float, default=0.7)
    sim.add_argument("--keys", default="sticky", choices=("threshold", "sample", "sticky"))
    sim.add_argument("--travel", type=float, default=0.0, metavar="BLOCKS",
                     help="only get to the next block the player mined, from where it was at least this far away")
    sim.add_argument("--no-warp", action="store_true", help="never ask for a teleport")
    sim.add_argument("--still", type=float, default=0.2)
    sim.add_argument("--switch", type=float, default=0.3)
    sim.add_argument("--sharpen", type=float, default=1.5)
    sim.add_argument("--out", type=Path, help="write every rollout as a JSON line here")

    exam = commands.add_parser("exam", help="one exam per skill: a single command the player once carried out")
    exam.add_argument("--run", type=Path, required=True)
    exam.add_argument("--recordings", type=Path, default=DATA / "recordings")
    exam.add_argument("--every", type=int, default=1, help="take every n-th case of each skill")
    exam.add_argument("--workers", type=int, default=6)
    exam.add_argument("--out", type=Path, help="write every case as a JSON line here")

    args = parser.parse_args()
    if args.command == "extract":
        from .features import VERSION, extract
        from .session import find_sessions

        for session in find_sessions(args.recordings):
            out = args.features / session.name
            done = out / "names.json"
            if not args.force and done.exists() and f'"version": {VERSION},' in done.read_text():
                continue
            print(extract(session, out), flush=True)
    elif args.command == "sim":
        import json

        from .live import Decode, load_policy
        from .session import find_sessions
        from .sim import find_starts, mean, rollouts

        checkpoint = args.run / "policy.pt" if args.run.is_dir() else args.run
        policy, vocab = load_policy(checkpoint)
        decode = Decode(args.camera, temperature=args.temperature, hold=args.hold, switch=args.switch,
                        keys=args.keys, sharpen=args.sharpen, still=args.still)  # fmt: skip
        results = []
        for session in find_sessions(args.recordings):
            starts = find_starts(session, args.ticks, args.every, args.travel)
            for result in rollouts(policy, vocab, starts, args.ticks, decode, warp=not args.no_warp):
                results.append(result)
                print(json.dumps(result), flush=True)
        print("mean " + json.dumps(mean(results)), flush=True)
        if args.out:
            args.out.write_text("".join(json.dumps(result) + "\n" for result in results))
    elif args.command == "exam":
        import json

        from .exam import marks, sit

        results = sit(args.run / "policy.pt" if args.run.is_dir() else args.run, args.recordings, args.every,
                      args.workers)  # fmt: skip
        for skill, line in marks(results).items():
            print(skill, json.dumps(line), flush=True)
        if args.out:
            args.out.write_text("".join(json.dumps(result) + "\n" for result in results))
    elif args.command == "serve":
        from .live import Decode
        from .live import serve as play

        checkpoint = args.run / "policy.pt" if args.run.is_dir() else args.run
        decode = Decode(args.camera, temperature=args.temperature, hold=args.hold)
        play(checkpoint, args.kind or ["tungsten"], args.port, decode)
    else:
        from .model import Config
        from .train import Run
        from .train import train as fit

        run = Run(args.features, args.out, steps=args.steps, batch=args.batch, overfit=args.overfit,
                  eval_every=args.eval_every, lr=args.lr, change_weight=args.change_weight, blind=args.blind,
                  free=args.free, shaped=args.shaped_blocks, seed=args.seed, keep_all=args.keep_all, device=args.device,
                  threads=args.threads)  # fmt: skip
        fit(run, Config(hidden=args.hidden, far=True, aim=not args.no_aim))
