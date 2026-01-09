import runpy
import sys
from pathlib import Path

import pytest
import torch

from lfm.config import ModelConfig
from lfm.model import LFMForCausalLM
from lfm.sample import build_arg_parser, load_model, sample_text
from lfm.train import save_checkpoint


def test_config_json_roundtrip(tmp_path):
    config = ModelConfig(hidden_dim=16, num_layers=3, max_seq_len=64)
    path = tmp_path / "config.json"
    config.save_json(path)
    loaded = ModelConfig.load_json(path)
    assert loaded == config


def test_sample_text_and_loader(tmp_path):
    config = ModelConfig(vocab_size=256, hidden_dim=8, num_heads=2, num_kv_groups=1, num_layers=1, ffn_dim=16)
    model = LFMForCausalLM(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ckpt = tmp_path / "ckpt.pt"
    save_checkpoint(model, optimizer, ckpt)
    config_path = tmp_path / "config.json"
    config.save_json(config_path)

    loaded_model = load_model(None, "cpu")
    assert isinstance(loaded_model, LFMForCausalLM)
    loaded_model = load_model(config_path, "cpu")
    assert loaded_model.config.hidden_dim == 8

    text = sample_text(model, prompt="hi", max_new_tokens=2, temperature=0.0, top_k=None)
    assert isinstance(text, str)

    parser = build_arg_parser()
    args = parser.parse_args(["--checkpoint", str(ckpt)])
    assert args.checkpoint == ckpt

    argv = ["lfm.sample", "--checkpoint", str(ckpt), "--config", str(config_path)]
    with pytest.raises(SystemExit):
        sys.argv = argv
        runpy.run_module("lfm.sample", run_name="__main__")


def test_sample_load_model_with_config(tmp_path):
    config = ModelConfig(hidden_dim=16, num_layers=3)
    path = tmp_path / "config.json"
    config.save_json(path)
    model = load_model(path, "cpu")
    assert model.config.hidden_dim == 16
