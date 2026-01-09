import torch
import pytest

from lfm.config import ModelConfig
from lfm.model import LFMBlock, LFMModel
from lfm.multimodal import ModalConnector, prepend_modal_tokens
from lfm.rope import build_rope_cache


def test_config_validate_errors():
    with pytest.raises(ValueError):
        ModelConfig(hidden_dim=10, num_heads=3).validate()
    with pytest.raises(ValueError):
        ModelConfig(num_heads=4, num_kv_groups=3).validate()
    with pytest.raises(ValueError):
        ModelConfig(conv_kernel=4).validate()
    with pytest.raises(ValueError):
        ModelConfig(num_layers=0).validate()


def test_rope_cache_even_head_dim():
    with pytest.raises(ValueError):
        build_rope_cache(4, 3, 10000.0, device=torch.device("cpu"))


def test_lfm_block_conv_and_attention():
    config = ModelConfig(hidden_dim=8, num_heads=2, num_kv_groups=1, num_layers=2, conv_layers=(0,))
    conv_block = LFMBlock(config, 0)
    attn_block = LFMBlock(config, 1)
    x = torch.randn(2, 5, 8)
    assert conv_block(x).shape == x.shape
    assert attn_block(x).shape == x.shape


def test_lfm_model_forward():
    config = ModelConfig(vocab_size=32, hidden_dim=8, num_heads=2, num_kv_groups=1, num_layers=2, ffn_dim=16)
    model = LFMModel(config)
    tokens = torch.randint(0, config.vocab_size, (2, 6))
    logits = model(tokens)
    assert logits.shape == (2, 6, config.vocab_size)
    assert torch.isfinite(logits).all()


def test_modal_connector_and_prepend():
    connector = ModalConnector(input_dim=4, hidden_dim=6, num_tokens=3)
    features = torch.randn(2, 4)
    modal_tokens = connector(features)
    assert modal_tokens.shape == (2, 3, 6)
    tokens = torch.randn(2, 5, 6)
    combined = prepend_modal_tokens(tokens, modal_tokens)
    assert combined.shape == (2, 8, 6)
    assert torch.equal(prepend_modal_tokens(tokens, None), tokens)
