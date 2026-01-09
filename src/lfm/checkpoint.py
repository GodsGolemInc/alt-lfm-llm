from __future__ import annotations

from pathlib import Path

import torch

from .config import ModelConfig
from .tokenizer import ByteTokenizer


def save_checkpoint(path: Path, model, optimizer, config: ModelConfig, tokenizer: ByteTokenizer) -> None:
    payload = {
        "format_version": 1,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": config.to_dict(),
        "tokenizer": {"vocab_size": tokenizer.vocab_size, "type": "byte"},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: Path, model, optimizer) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location="cpu")
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    return payload


def load_config_from_checkpoint(path: Path) -> ModelConfig:
    if not path.exists():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location="cpu")
    return ModelConfig.from_dict(payload["config"])


def get_format_version(path: Path) -> int:
    payload = torch.load(path, map_location="cpu")
    return int(payload.get("format_version", 0))
