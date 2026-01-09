from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .model import LFMForCausalLM


def train_step(
    model: LFMForCausalLM,
    optimizer: torch.optim.Optimizer,
    tokens: torch.Tensor,
    grad_clip: float | None = None,
) -> float:
    if tokens.ndim != 2:
        raise ValueError("tokens must be 2D (batch, seq)")
    if tokens.dtype not in (torch.int64, torch.int32):
        raise ValueError("tokens must be integer indices")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    _, loss = model(tokens, targets=tokens)
    if loss is None:
        raise RuntimeError("loss should not be None for training")
    loss.backward()
    if grad_clip is not None:
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return float(loss.detach().cpu().item())


def save_checkpoint(model: LFMForCausalLM, optimizer: torch.optim.Optimizer, path: Path) -> None:
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(model: LFMForCausalLM, optimizer: torch.optim.Optimizer, path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location="cpu")
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
