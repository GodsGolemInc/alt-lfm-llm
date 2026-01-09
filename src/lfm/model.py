from __future__ import annotations

import torch
from torch import nn

from .attention import GQAttention
from .blocks import FeedForward, GatedConvBlock, RMSNorm
from .config import ModelConfig


class LFMBlock(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.is_conv = config.is_conv_layer(layer_idx)
        if self.is_conv:
            self.mixer = GatedConvBlock(config.hidden_dim, config.conv_kernel)
        else:
            self.norm = RMSNorm(config.hidden_dim)
            self.mixer = GQAttention(
                config.hidden_dim,
                config.num_heads,
                config.num_kv_groups,
                config.max_seq_len,
                config.rope_theta,
            )
        self.ffn_norm = RMSNorm(config.hidden_dim)
        self.ffn = FeedForward(config.hidden_dim, config.ffn_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_conv:
            x = self.mixer(x)
        else:
            x = x + self.mixer(self.norm(x))
        return x + self.ffn(self.ffn_norm(x))


class LFMModel(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.hidden_dim)
        self.layers = nn.ModuleList(
            [LFMBlock(config, idx) for idx in range(config.num_layers)]
        )
        self.norm = RMSNorm(config.hidden_dim)
        self.head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embed(tokens)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        return self.head(x)
