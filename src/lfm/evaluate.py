from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from .checkpoint import load_checkpoint, load_config_from_checkpoint
from .model import LFMForCausalLM
from .train_cli import build_dataset


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate loss on cached tensor data.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--dump-losses", type=Path, default=None, help="Optional path to write per-batch losses.")
    return parser


def evaluate_cached(
    data_path: Path,
    checkpoint: Path,
    batch_size: int,
    seq_len: int,
    device: str,
    max_steps: int,
    dump_losses: Path | None = None,
) -> float:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if seq_len <= 1:
        raise ValueError("seq_len must be greater than 1")
    if max_steps < 0:
        raise ValueError("max_steps must be non-negative")

    dataset = build_dataset(data_path, seq_len)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    config = load_config_from_checkpoint(checkpoint)
    model = LFMForCausalLM(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    load_checkpoint(checkpoint, model, optimizer)
    model.eval()

    total_loss = 0.0
    total_batches = 0
    steps = 0
    per_batch = []
    with torch.no_grad():
        for tokens, targets in loader:
            logits, loss = model(tokens.to(device), targets=targets.to(device))
            if loss is None:
                raise RuntimeError("loss is None during evaluation")
            value = float(loss.detach().cpu().item())
            total_loss += value
            per_batch.append(value)
            total_batches += 1
            steps += 1
            if max_steps and steps >= max_steps:
                break
    if total_batches == 0:
        raise RuntimeError("no batches evaluated")
    if dump_losses is not None:
        dump_losses.parent.mkdir(parents=True, exist_ok=True)
        dump_losses.write_text("\n".join(f"{loss:.6f}" for loss in per_batch), encoding="utf-8")
    return total_loss / total_batches


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    loss = evaluate_cached(
        data_path=args.data,
        checkpoint=args.checkpoint,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        device=args.device,
        max_steps=args.max_steps,
        dump_losses=args.dump_losses,
    )
    print(f"loss={loss:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
