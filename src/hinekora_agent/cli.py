"""hka extract | train | serve"""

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
    train.add_argument("--overfit", type=int, default=0, metavar="WINDOWS")
    train.add_argument("--device", default="auto")
    train.add_argument("--threads", type=int, default=4)

    serve = commands.add_parser("serve", help="play: answer the mod's Agent feature with the policy's inputs")
    serve.add_argument("--run", type=Path, required=True, help="a training output folder, or a policy.pt")
    serve.add_argument("--kind", action="append", required=True, metavar="NAME",
                       help="what to mine: tungsten, umber, glacite, gemstone or a block id; repeatable")  # fmt: skip
    serve.add_argument("--port", type=int, default=25599)
    serve.add_argument("--temperature", type=float, default=0.7, help="camera sampling; 0 takes the likeliest turn")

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
    elif args.command == "serve":
        from .live import Decode
        from .live import serve as play

        checkpoint = args.run / "policy.pt" if args.run.is_dir() else args.run
        play(checkpoint, args.kind, args.port, Decode(temperature=args.temperature))
    else:
        from .model import Config
        from .train import Run
        from .train import train as fit

        run = Run(args.features, args.out, steps=args.steps, batch=args.batch, overfit=args.overfit,
                  eval_every=args.eval_every, lr=args.lr, device=args.device, threads=args.threads)  # fmt: skip
        fit(run, Config(hidden=args.hidden))
