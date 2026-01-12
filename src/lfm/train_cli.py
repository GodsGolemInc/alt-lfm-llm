from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from .checkpoint import load_checkpoint, save_checkpoint
from .config import ModelConfig
from .metrics import append_metric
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
    parser.add_argument("--log-every", type=int, default=0, help="Print loss every N steps (0 disables).")
    parser.add_argument("--grad-clip", type=float, default=None, help="Optional gradient clipping value.")
    parser.add_argument("--progress", action="store_true", help="Print a simple progress indicator.")
    parser.add_argument("--metrics", type=Path, default=None, help="Optional JSONL metrics log.")
    parser.add_argument("--run-id", type=str, default=None, help="Optional run identifier for metrics.")
    parser.add_argument("--config", type=Path, default=None, help="Optional JSON config for overrides.")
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


def apply_overrides(base: dict, overrides: dict) -> dict:
    merged = dict(base)
    for key, value in overrides.items():
        if key in merged and value is not None:
            merged[key] = value
    return merged


def load_overrides(config_path: Path | None) -> dict:
    if config_path is None:
        return {}
    return ModelConfig.load_json(config_path).to_dict()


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
    log_every: int = 0,
    grad_clip: float | None = None,
    progress: bool = False,
    metrics: Path | None = None,
    run_id: str | None = None,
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
    if log_every < 0:
        raise ValueError("log_every must be non-negative")
    if grad_clip is not None and grad_clip <= 0:
        raise ValueError("grad_clip must be positive when set")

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
    total_steps = epochs * len(loader)
    for _ in range(epochs):
        for tokens, _ in loader:
            loss = train_step(model, optimizer, tokens.to(device), grad_clip=grad_clip)
            last_loss = loss
            step += 1
            if log_every and step % log_every == 0:
                print(f"step={step} loss={loss:.4f}")
            if progress:
                print(f"progress {step}/{total_steps}")
            if metrics is not None:
                append_metric(metrics, {"step": step, "loss": loss}, run_id=run_id)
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
    overrides = load_overrides(args.config)
    params = apply_overrides(
        {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "lr": args.lr,
            "device": args.device,
            "max_steps": args.max_steps,
            "seed": args.seed,
            "log_every": args.log_every,
            "grad_clip": args.grad_clip,
            "progress": args.progress,
        },
        overrides,
    )
    train_cached(
        data_path=args.data,
        epochs=params["epochs"],
        batch_size=params["batch_size"],
        seq_len=params["seq_len"],
        lr=params["lr"],
        device=params["device"],
        max_steps=params["max_steps"],
        seed=params["seed"],
        save=args.save,
        resume=args.resume,
        log_every=params["log_every"],
        grad_clip=params["grad_clip"],
        progress=params["progress"],
        metrics=args.metrics,
        run_id=args.run_id,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
