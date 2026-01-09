from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .checkpoint import load_checkpoint, load_config_from_checkpoint
from .config import ModelConfig
from .model import LFMForCausalLM
from .tokenizer import ByteTokenizer


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sample from a tiny LFM-style model.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", type=str, default="")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--config", type=Path, default=None)
    return parser


def load_model(config_path: Path | None, checkpoint: Path | None, device: str) -> LFMForCausalLM:
    if config_path is not None:
        config = ModelConfig.load_json(config_path)
    elif checkpoint is not None:
        config = load_config_from_checkpoint(checkpoint)
    else:
        config = ModelConfig()
    model = LFMForCausalLM(config).to(device)
    return model


def sample_text(
    model: LFMForCausalLM,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
) -> str:
    tokenizer = ByteTokenizer()
    ids = tokenizer.encode(prompt)
    if not ids:
        ids = [0]
    tokens = torch.tensor([ids], dtype=torch.long, device=next(model.parameters()).device)
    output = model.generate(tokens, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k)
    return tokenizer.decode(output[0].tolist())


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    model = load_model(args.config, args.checkpoint, args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    load_checkpoint(args.checkpoint, model, optimizer)
    text = sample_text(
        model=model,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
