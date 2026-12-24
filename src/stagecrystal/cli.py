"""Unified StageCrystal command-line interface."""
import argparse

from .config import dump_config, load_config


def main(argv=None):
    parser = argparse.ArgumentParser(prog="stagecrystal")
    parser.add_argument(
        "command",
        choices=(
            "prep",
            "train-composition",
            "train-lattice",
            "train-coord",
            "swa",
            "generate",
            "generate-inverse",
            "eval",
            "sweep",
            "inspect-config",
        ),
    )
    parser.add_argument("--config", help="Path to YAML preset (required for all commands except swa)")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--inputs", nargs="+", help="Checkpoint paths to average (used with swa)")
    parser.add_argument("--output", help="Output checkpoint path (used with swa)")
    args = parser.parse_args(argv)

    if args.command == "swa":
        if not args.inputs or not args.output:
            parser.error("swa requires --inputs (2+ checkpoints) and --output")
        from .training.swa import average_checkpoints
        average_checkpoints(args.inputs, args.output)
        print(args.output)
        return

    if not args.config:
        parser.error(f"{args.command} requires --config")

    cfg = load_config(args.config, args.overrides)
    if args.command == "inspect-config":
        print(dump_config(cfg), end="")
    elif args.command == "prep":
        from .data.prep import prep
        prep(cfg)
    elif args.command == "train-composition":
        from .training.train_composition import train_composition
        train_composition(cfg)
    elif args.command == "train-lattice":
        from .training.train_lattice import train_lattice
        train_lattice(cfg)
    elif args.command == "train-coord":
        from .training.train_coord import train_coord
        train_coord(cfg)
    elif args.command == "generate-inverse":
        from .inference.inverse import generate_inverse
        print(generate_inverse(cfg))
    elif args.command == "eval":
        from .evaluation.matcher import evaluate
        if cfg["generation"]["use_lock"]:
            from .inference.generate import apply_lock
            from .runtime import setup
            setup(cfg)
            apply_lock(cfg)
        evaluate(cfg)
    else:
        from .inference.generate import generate, sweep
        if args.command == "generate":
            print(generate(cfg))
        else:
            print(sweep(cfg)["best"])


if __name__ == "__main__":
    main()
