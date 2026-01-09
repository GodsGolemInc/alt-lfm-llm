import torch

from lfm.attention import GQAttention
from lfm.rope import apply_rope, build_rope_cache


def test_rope_rotation_preserves_norm():
    cos, sin = build_rope_cache(4, 4, 10000.0, device=torch.device("cpu"))
    x = torch.randn(1, 4, 2, 4)
    out = apply_rope(x, cos, sin)
    torch.testing.assert_close(out.norm(dim=-1), x.norm(dim=-1))


def test_gqa_attention_forward_twice():
    attn = GQAttention(hidden_dim=8, num_heads=2, num_kv_groups=1, max_seq_len=8, rope_theta=10000.0)
    x = torch.randn(1, 4, 8)
    out1 = attn(x)
    out2 = attn(x)
    assert out1.shape == x.shape
    assert out2.shape == x.shape
    assert torch.isfinite(out1).all()
    assert torch.isfinite(out2).all()
