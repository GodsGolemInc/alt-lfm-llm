from __future__ import annotations

import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(norm + self.eps)
        return x * self.weight


def swiglu(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.nn.functional.silu(x1) * x2


class FeedForward(nn.Module):
    def __init__(self, hidden_dim: int, ffn_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, ffn_dim * 2)
        self.fc2 = nn.Linear(ffn_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(swiglu(self.fc1(x)))


class GatedConvBlock(nn.Module):
    def __init__(self, hidden_dim: int, kernel_size: int) -> None:
        super().__init__()
        self.norm = RMSNorm(hidden_dim)
        self.input_linear = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.conv = nn.Conv1d(
            hidden_dim,
            hidden_dim,
            kernel_size,
            groups=hidden_dim,
            padding=kernel_size // 2,
        )
        self.output_linear = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        u, v = self.input_linear(x).chunk(2, dim=-1)
        conv_out = self.conv(v.transpose(1, 2)).transpose(1, 2)
        gated = torch.sigmoid(u) * conv_out
        return self.output_linear(gated) + residual
