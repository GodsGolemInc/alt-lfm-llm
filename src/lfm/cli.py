from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .checkpoint import load_checkpoint, save_checkpoint
from .config import ModelConfig
from .data import ByteDataset
from .model import LFMForCausalLM
from .tokenizer import ByteTokenizer
from .train import train_step


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a tiny LFM-style model.")
    parser.add_argument("--text", type=Path, required=True, help="Path to UTF-8 text file.")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--max-steps", type=int, default=0, help="Stop after N steps (0 = no limit).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save", type=Path, default=None, help="Path to save a checkpoint.")
    parser.add_argument("--resume", type=Path, default=None, help="Path to resume from a checkpoint.")
    return parser


def train_loop(
    text: str,
    epochs: int,
    batch_size: int,
    seq_len: int,
    lr: float,
    device: str,
    max_steps: int = 0,
    seed: int = 42,
    save: Path | None = None,
    resume: Path | None = None,
) -> float:
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if seq_len <= 1:
        raise ValueError("seq_len must be greater than 1")
    if lr <= 0:
        raise ValueError("lr must be positive")
    if max_steps < 0:
        raise ValueError("max_steps must be non-negative")

    torch.manual_seed(seed)
    tokenizer = ByteTokenizer()
    data = tokenizer.encode(text)
    dataset = ByteDataset(data, block_size=seq_len)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_dim=64,
        num_layers=2,
        num_heads=4,
        num_kv_groups=2,
        ffn_dim=128,
        max_seq_len=seq_len,
    )
    model = LFMForCausalLM(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    tokenizer = ByteTokenizer()
    if resume is not None:
        load_checkpoint(resume, model, optimizer)

    last_loss = 0.0
    step = 0
    for _ in range(epochs):
        for batch in loader:
            tokens, _ = batch
            loss = train_step(model, optimizer, tokens.to(device))
            last_loss = loss
            step += 1
            if max_steps and step >= max_steps:
                if save is not None:
                    save_checkpoint(save, model, optimizer, config, tokenizer)
                return last_loss
    if save is not None:
        save_checkpoint(save, model, optimizer, config, tokenizer)
    return last_loss


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    text = args.text.read_text(encoding="utf-8")
    train_loop(
        text=text,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr,
        device=args.device,
        max_steps=args.max_steps,
        seed=args.seed,
        save=args.save,
        resume=args.resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
