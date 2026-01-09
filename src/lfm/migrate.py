from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .checkpoint import get_format_version, save_checkpoint
from .config import ModelConfig
from .model import LFMForCausalLM
from .tokenizer import ByteTokenizer


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Migrate checkpoints to latest format.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def migrate_checkpoint(input_path: Path, output_path: Path) -> None:
    payload = torch.load(input_path, map_location="cpu")
    if get_format_version(input_path) >= 1:
        torch.save(payload, output_path)
        return
    config = ModelConfig.from_dict(payload["config"])
    tokenizer = ByteTokenizer()
    model = LFMForCausalLM(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    save_checkpoint(output_path, model, optimizer, config, tokenizer)


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    migrate_checkpoint(args.input, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
