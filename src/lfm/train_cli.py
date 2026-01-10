from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from .checkpoint import load_checkpoint, save_checkpoint
from .config import ModelConfig
from .model import LFMForCausalLM
from .tokenizer import ByteTokenizer
from .train import train_step


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train using cached tensor data.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    return parser


def build_dataset(data_path: Path, seq_len: int) -> TensorDataset:
    data = torch.load(data_path)
    if data.ndim != 1:
        raise ValueError("cached data must be 1D tensor")
    if data.numel() < seq_len + 1:
        raise ValueError("cached data is too short for the given seq_len")
    x = data[:-1]
    y = data[1:]
    windows = x.unfold(0, seq_len, 1)
    targets = y.unfold(0, seq_len, 1)
    return TensorDataset(windows, targets)


def train_cached(
    data_path: Path,
    epochs: int,
    batch_size: int,
    seq_len: int,
    lr: float,
    device: str,
    max_steps: int,
    seed: int,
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
    dataset = build_dataset(data_path, seq_len)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    config = ModelConfig(
        vocab_size=ByteTokenizer().vocab_size,
        hidden_dim=64,
        num_layers=2,
        num_heads=4,
        num_kv_groups=2,
        ffn_dim=128,
        max_seq_len=seq_len,
    )
    model = LFMForCausalLM(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    if resume is not None:
        load_checkpoint(resume, model, optimizer)

    last_loss = 0.0
    step = 0
    for _ in range(epochs):
        for tokens, _ in loader:
            loss = train_step(model, optimizer, tokens.to(device))
            last_loss = loss
            step += 1
            if max_steps and step >= max_steps:
                if save is not None:
                    save_checkpoint(save, model, optimizer, config, ByteTokenizer())
                return last_loss
    if save is not None:
        save_checkpoint(save, model, optimizer, config, ByteTokenizer())
    return last_loss


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    train_cached(
        data_path=args.data,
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
