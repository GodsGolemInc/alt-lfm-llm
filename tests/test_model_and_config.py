import torch
import pytest

from lfm.config import ModelConfig
from lfm.model import LFMBlock, LFMForCausalLM, LFMModel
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
    with pytest.raises(ValueError):
        ModelConfig(max_seq_len=0).validate()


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


def test_lfm_causal_lm_loss_and_generate():
    config = ModelConfig(vocab_size=8, hidden_dim=8, num_heads=2, num_kv_groups=1, num_layers=1, ffn_dim=16)
    model = LFMForCausalLM(config)
    with torch.no_grad():
        model.model.head.weight.zero_()
    tokens = torch.randint(0, config.vocab_size, (1, 4))
    logits, loss = model(tokens, targets=tokens)
    assert logits.shape == (1, 4, config.vocab_size)
    assert loss is not None
    out = model.generate(tokens, max_new_tokens=2, eos_token_id=None)
    assert out.shape == (1, 6)
    early = model.generate(tokens, max_new_tokens=2, eos_token_id=0)
    assert early.shape == (1, 5)
    torch.manual_seed(0)
    sampled = model.generate(tokens, max_new_tokens=2, temperature=1.0, top_k=1)
    assert sampled.shape == (1, 6)


def test_lfm_causal_lm_errors():
    config = ModelConfig(vocab_size=8, hidden_dim=8, num_heads=2, num_kv_groups=1, num_layers=1, ffn_dim=16)
    model = LFMForCausalLM(config)
    tokens = torch.randint(0, config.vocab_size, (1, 4))
    with pytest.raises(ValueError):
        model(tokens, targets=torch.randint(0, config.vocab_size, (1, 3)))
    with pytest.raises(ValueError):
        model.generate(tokens, max_new_tokens=-1)
    with pytest.raises(ValueError):
        model.generate(tokens, max_new_tokens=1, temperature=-1.0)
    with pytest.raises(ValueError):
        model.generate(tokens, max_new_tokens=1, temperature=1.0, top_k=0)


def test_modal_connector_and_prepend():
    connector = ModalConnector(input_dim=4, hidden_dim=6, num_tokens=3)
    features = torch.randn(2, 4)
    modal_tokens = connector(features)
    assert modal_tokens.shape == (2, 3, 6)
    tokens = torch.randn(2, 5, 6)
    combined = prepend_modal_tokens(tokens, modal_tokens)
    assert combined.shape == (2, 8, 6)
    assert torch.equal(prepend_modal_tokens(tokens, None), tokens)
