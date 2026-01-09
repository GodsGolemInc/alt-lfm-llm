from __future__ import annotations

import torch


def build_rope_cache(max_seq_len: int, head_dim: int, theta: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if head_dim % 2 != 0:
        raise ValueError("head_dim must be even for RoPE")
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    positions = torch.arange(max_seq_len, device=device).float()
    freqs = torch.einsum("i,j->ij", positions, inv_freq)
    cos = freqs.cos()
    sin = freqs.sin()
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (batch, seq, heads, head_dim)
    bsz, seq_len, heads, head_dim = x.shape
    x = x.view(bsz, seq_len, heads, head_dim // 2, 2)
    cos = cos[:seq_len, :].view(1, seq_len, 1, head_dim // 2)
    sin = sin[:seq_len, :].view(1, seq_len, 1, head_dim // 2)
    x1 = x[..., 0]
    x2 = x[..., 1]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).view(bsz, seq_len, heads, head_dim)
