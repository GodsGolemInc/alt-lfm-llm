from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .tokenizer import ByteTokenizer


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Tokenize text into a cached tensor file.")
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def tokenize_file(text_path: Path, output_path: Path) -> None:
    text = text_path.read_text(encoding="utf-8")
    tokenizer = ByteTokenizer()
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, output_path)


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    tokenize_file(args.text, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
