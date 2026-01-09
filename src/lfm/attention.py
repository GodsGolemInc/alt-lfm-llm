from __future__ import annotations

import math
import torch
from torch import nn

from .blocks import RMSNorm
from .rope import apply_rope, build_rope_cache


class GQAttention(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        num_kv_groups: int,
        max_seq_len: int,
        rope_theta: float,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_kv_groups = num_kv_groups
        self.head_dim = hidden_dim // num_heads
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, self.head_dim * num_kv_groups, bias=False)
        self.v_proj = nn.Linear(hidden_dim, self.head_dim * num_kv_groups, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.register_buffer("rope_cos", torch.empty(0), persistent=False)
        self.register_buffer("rope_sin", torch.empty(0), persistent=False)
        self.max_seq_len = max_seq_len
        self.rope_theta = rope_theta

    def _ensure_rope_cache(self, device: torch.device) -> None:
        if self.rope_cos.numel() == 0 or self.rope_cos.device != device:
            cos, sin = build_rope_cache(self.max_seq_len, self.head_dim, self.rope_theta, device)
            self.rope_cos = cos
            self.rope_sin = sin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        self._ensure_rope_cache(x.device)
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_groups, self.head_dim)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_groups, self.head_dim)

        q = self.q_norm(q)
        k = self.k_norm(k)
        q = apply_rope(q, self.rope_cos, self.rope_sin)
        k = apply_rope(k, self.rope_cos, self.rope_sin)

        group_size = self.num_heads // self.num_kv_groups
        k = k.repeat_interleave(group_size, dim=2)
        v = v.repeat_interleave(group_size, dim=2)

        attn_scores = torch.einsum("bthd,bshd->bhts", q, k) / math.sqrt(self.head_dim)
        causal = torch.tril(torch.ones(seq_len, seq_len, device=x.device)).bool()
        attn_scores = attn_scores.masked_fill(~causal, float("-inf"))
        attn_weights = torch.softmax(attn_scores, dim=-1)
        context = torch.einsum("bhts,bshd->bthd", attn_weights, v)
        context = context.reshape(bsz, seq_len, self.hidden_dim)
        return self.out_proj(context)
