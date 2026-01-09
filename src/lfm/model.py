from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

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


class LFMForCausalLM(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.model = LFMModel(config)
        self.config = config

    def forward(
        self, tokens: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        logits = self.model(tokens)
        loss = None
        if targets is not None:
            if targets.shape != tokens.shape:
                raise ValueError("targets must match tokens shape")
            shift_logits = logits[:, :-1, :].contiguous()
            shift_targets = targets[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_targets.view(-1),
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        tokens: torch.Tensor,
        max_new_tokens: int,
        eos_token_id: int | None = None,
        temperature: float = 0.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be positive when set")
        for _ in range(max_new_tokens):
            logits = self.model(tokens)
            last_logits = logits[:, -1, :]
            if temperature > 0:
                scaled = last_logits / temperature
                if top_k is not None:
                    top_values, _ = torch.topk(scaled, top_k, dim=-1)
                    min_values = top_values[:, -1].unsqueeze(-1)
                    scaled = torch.where(scaled < min_values, torch.tensor(float("-inf"), device=scaled.device), scaled)
                probs = torch.softmax(scaled, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = last_logits.argmax(dim=-1, keepdim=True)
            tokens = torch.cat([tokens, next_token], dim=1)
            if eos_token_id is not None and torch.all(next_token == eos_token_id):
                break
        return tokens
