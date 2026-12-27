"""No implicit optimizer entry point."""

import argparse
import json
import sys
from .common import CFG, GROUPS, MODELS, validate


def parser():
    p = argparse.ArgumentParser(description="Qwen3 ToolRL plan B. Default: pilot only.")
    commands = p.add_subparsers(dest="cmd")
    for cmd in ("check", "prepare", "cache-models", "pilot", "pilot-report", "summary", "simulate"):
        commands.add_parser(cmd)
    smoke = commands.add_parser("cpu-prefix")
    smoke.add_argument("--model", choices=MODELS, required=True)
    price = commands.add_parser("estimate")
    price.add_argument("--steps", type=int, default=CFG["steps"])
    price.add_argument("--hourly-price", type=float, required=True)
    price.add_argument("--eval-seconds", type=float)
    for cmd in ("train", "evaluate"):
        sub = commands.add_parser(cmd)
        sub.add_argument("--model", choices=MODELS, required=True)
        sub.add_argument(
            "--group", choices=list(GROUPS) + (["Base"] if cmd == "evaluate" else []), required=True
        )
        if cmd == "train":
            sub.add_argument("--steps", type=int, default=CFG["steps"])
            sub.add_argument("--resume", action="store_true")
            sub.add_argument("--hourly-price", type=float, default=0)
            sub.add_argument("--eval-seconds", type=float)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    validate()
    if args.cmd == "check":
        from .runtime import environment

        print(json.dumps(environment(), indent=2))
    elif args.cmd == "prepare":
        from .data import prepare

        prepare()
    elif args.cmd == "cache-models":
        from .assets import model_dir

        for m in MODELS:
            print(model_dir(m, weights=True))
    elif args.cmd == "cpu-prefix":
        from .runtime import cpu_smoke

        cpu_smoke(args.model)
    elif args.cmd == "simulate":
        from .simulate import simulate

        simulate()
    elif args.cmd == "estimate":
        from .train import estimate

        print(json.dumps(estimate(args.steps, args.hourly_price, args.eval_seconds), indent=2))
    elif args.cmd in (None, "pilot"):
        from .pilot import run

        run()
    elif args.cmd == "pilot-report":
        from .pilot import report

        report()
    elif args.cmd == "train":
        from .train import train

        train(args.model, args.group, args.steps, args.resume, args.hourly_price, args.eval_seconds)
    elif args.cmd == "evaluate":
        from .evaluation import evaluate

        evaluate(args.model, args.group)
    elif args.cmd == "summary":
        from .evaluation import summary

        summary()


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        sys.exit(f"Stopped: {exc}")
