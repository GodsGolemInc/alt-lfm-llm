import runpy
import sys

import pytest
import torch

from lfm.checkpoint import save_checkpoint
from lfm.config import ModelConfig
from lfm.dataset_cli import build_arg_parser as data_parser, tokenize_file
from lfm.migrate import build_arg_parser as migrate_parser, migrate_checkpoint
from lfm.model import LFMForCausalLM
from lfm.tokenizer import ByteTokenizer


def test_migrate_checkpoint(tmp_path):
    config = ModelConfig(hidden_dim=8, num_layers=1)
    model = LFMForCausalLM(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ckpt = tmp_path / "ckpt.pt"
    save_checkpoint(ckpt, model, optimizer, config, ByteTokenizer())

    out_path = tmp_path / "migrated.pt"
    migrate_checkpoint(ckpt, out_path)
    payload = torch.load(out_path, map_location="cpu")
    assert payload["format_version"] == 1

    parser = migrate_parser()
    args = parser.parse_args(["--input", str(ckpt), "--output", str(out_path)])
    assert args.input == ckpt

    argv = ["lfm.migrate", "--input", str(ckpt), "--output", str(out_path)]
    with pytest.raises(SystemExit):
        sys.argv = argv
        runpy.run_module("lfm.migrate", run_name="__main__")


def test_migrate_old_checkpoint(tmp_path):
    config = ModelConfig(hidden_dim=8, num_layers=1)
    model = LFMForCausalLM(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": config.to_dict(),
    }
    old_path = tmp_path / "old.pt"
    torch.save(payload, old_path)

    new_path = tmp_path / "new.pt"
    migrate_checkpoint(old_path, new_path)
    new_payload = torch.load(new_path, map_location="cpu")
    assert new_payload["format_version"] == 1


def test_dataset_cli(tmp_path):
    text_path = tmp_path / "data.txt"
    text_path.write_text("hello", encoding="utf-8")
    out_path = tmp_path / "data.pt"

    tokenize_file(text_path, out_path)
    data = torch.load(out_path)
    assert data.dtype == torch.long

    parser = data_parser()
    args = parser.parse_args(["--text", str(text_path), "--output", str(out_path)])
    assert args.text == text_path

    argv = ["lfm.dataset_cli", "--text", str(text_path), "--output", str(out_path)]
    with pytest.raises(SystemExit):
        sys.argv = argv
        runpy.run_module("lfm.dataset_cli", run_name="__main__")
