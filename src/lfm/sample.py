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
    parser.add_argument("--stream", action="store_true", help="Stream tokens to stdout as they are generated.")
    parser.add_argument("--output", type=Path, default=None, help="Optional output file path.")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed for sampling.")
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


def _ensure_tokens(prompt: str, tokenizer: ByteTokenizer, device: torch.device) -> torch.Tensor:
    ids = tokenizer.encode(prompt)
    if not ids:
        ids = [0]
    return torch.tensor([ids], dtype=torch.long, device=device)


def sample_text(
    model: LFMForCausalLM,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
) -> str:
    tokenizer = ByteTokenizer()
    tokens = _ensure_tokens(prompt, tokenizer, next(model.parameters()).device)
    output = model.generate(tokens, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k)
    return tokenizer.decode(output[0].tolist())


def sample_stream(
    model: LFMForCausalLM,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
) -> str:
    tokenizer = ByteTokenizer()
    tokens = _ensure_tokens(prompt, tokenizer, next(model.parameters()).device)
    text_parts = []
    for _ in range(max_new_tokens):
        output = model.generate(tokens, max_new_tokens=1, temperature=temperature, top_k=top_k)
        new_token = output[:, -1:]
        tokens = output
        piece = tokenizer.decode(new_token[0].tolist())
        print(piece, end="", flush=True)
        text_parts.append(piece)
    return "".join(text_parts)


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.seed is not None:
        torch.manual_seed(args.seed)
    model = load_model(args.config, args.checkpoint, args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    load_checkpoint(args.checkpoint, model, optimizer)
    if args.stream:
        text = sample_stream(
            model=model,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        print("")
    else:
        text = sample_text(
            model=model,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        print(text)
    if args.output is not None:
        args.output.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
