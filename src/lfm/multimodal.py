from __future__ import annotations

import torch
from torch import nn


class ModalConnector(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_tokens: int) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.proj = nn.Linear(input_dim, hidden_dim * num_tokens)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch = features.shape[0]
        x = self.proj(features)
        return x.view(batch, self.num_tokens, -1)


def prepend_modal_tokens(tokens: torch.Tensor, modal_tokens: torch.Tensor) -> torch.Tensor:
    if modal_tokens is None:
        return tokens
    return torch.cat([modal_tokens, tokens], dim=1)
