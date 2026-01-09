from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .config import ModelConfig


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect checkpoint metadata.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    return parser


def inspect_checkpoint(path: Path) -> dict:
    payload = torch.load(path, map_location="cpu")
    info = {
        "format_version": payload.get("format_version", 0),
        "config": payload.get("config"),
        "tokenizer": payload.get("tokenizer"),
    }
    if info["config"] is None:
        info["config"] = ModelConfig().to_dict()
    return info


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    info = inspect_checkpoint(args.checkpoint)
    print(info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
