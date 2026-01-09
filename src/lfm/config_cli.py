from __future__ import annotations

import argparse
from pathlib import Path

from .config import ModelConfig


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect or validate model config.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--validate", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    config = ModelConfig.load_json(args.config)
    if args.validate:
        config.validate()
    print(config.to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
