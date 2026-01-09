import runpy
import sys
from unittest import mock

import pytest
import torch

from lfm.checkpoint import get_format_version, save_checkpoint
from lfm.config import ModelConfig
from lfm.inspect import build_arg_parser, inspect_checkpoint
from lfm.model import LFMForCausalLM
from lfm.sample import build_arg_parser as sample_parser
from lfm.tokenizer import ByteTokenizer


def test_inspect_checkpoint(tmp_path):
    config = ModelConfig(hidden_dim=8, num_layers=1)
    model = LFMForCausalLM(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ckpt = tmp_path / "ckpt.pt"
    save_checkpoint(ckpt, model, optimizer, config, ByteTokenizer())
    info = inspect_checkpoint(ckpt)
    assert info["config"]["hidden_dim"] == 8
    assert info["tokenizer"]["type"] == "byte"
    assert info["format_version"] == 1
    assert get_format_version(ckpt) == 1

    parser = build_arg_parser()
    args = parser.parse_args(["--checkpoint", str(ckpt)])
    assert args.checkpoint == ckpt

    payload = torch.load(ckpt, map_location="cpu")
    payload["config"] = None
    payload["format_version"] = 0
    torch.save(payload, ckpt)
    info = inspect_checkpoint(ckpt)
    assert info["config"]["hidden_dim"] == ModelConfig().hidden_dim
    assert info["format_version"] == 0

    argv = ["lfm.inspect", "--checkpoint", str(ckpt)]
    with pytest.raises(SystemExit):
        sys.argv = argv
        runpy.run_module("lfm.inspect", run_name="__main__")


def test_sample_seed_option():
    parser = sample_parser()
    args = parser.parse_args(["--checkpoint", "ckpt.pt", "--seed", "123"])
    assert args.seed == 123

    from lfm.sample import main

    with mock.patch("lfm.sample.load_checkpoint") as fake_load, \
        mock.patch("lfm.sample.load_config_from_checkpoint") as fake_cfg, \
        mock.patch("lfm.sample.sample_text") as fake_sample:
        fake_cfg.return_value = ModelConfig()
        fake_sample.return_value = "ok"
        assert main(["--checkpoint", "ckpt.pt", "--seed", "123"]) == 0
        assert fake_load.called
