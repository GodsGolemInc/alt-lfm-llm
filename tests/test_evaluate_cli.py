import runpy
import sys

import pytest
import torch

from lfm.checkpoint import save_checkpoint
from lfm.config import ModelConfig
from lfm.dataset_cli import tokenize_file
from lfm.evaluate import build_arg_parser, evaluate_cached
from lfm.model import LFMForCausalLM
from lfm.tokenizer import ByteTokenizer


def test_evaluate_cached(tmp_path):
    text_path = tmp_path / "data.txt"
    text_path.write_text("abcdefg" * 10, encoding="utf-8")
    data_path = tmp_path / "data.pt"
    tokenize_file(text_path, data_path)

    config = ModelConfig(hidden_dim=8, num_layers=1, max_seq_len=4)
    model = LFMForCausalLM(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ckpt = tmp_path / "ckpt.pt"
    save_checkpoint(ckpt, model, optimizer, config, ByteTokenizer())
    loss_path = tmp_path / "losses.txt"

    loss = evaluate_cached(
        data_path=data_path,
        checkpoint=ckpt,
        batch_size=2,
        seq_len=4,
        device="cpu",
        max_steps=1,
        dump_losses=loss_path,
    )
    assert isinstance(loss, float)
    assert loss_path.exists()

    parser = build_arg_parser()
    args = parser.parse_args(["--data", str(data_path), "--checkpoint", str(ckpt)])
    assert args.data == data_path

    argv = ["lfm.evaluate", "--data", str(data_path), "--checkpoint", str(ckpt), "--max-steps", "1"]
    with pytest.raises(SystemExit):
        sys.argv = argv
        runpy.run_module("lfm.evaluate", run_name="__main__")


def test_evaluate_errors(tmp_path):
    data_path = tmp_path / "data.pt"
    torch.save(torch.arange(20), data_path)
    ckpt = tmp_path / "ckpt.pt"
    torch.save({}, ckpt)
    with pytest.raises(ValueError):
        evaluate_cached(data_path, ckpt, batch_size=0, seq_len=4, device="cpu", max_steps=0)
    with pytest.raises(ValueError):
        evaluate_cached(data_path, ckpt, batch_size=2, seq_len=1, device="cpu", max_steps=0)
    with pytest.raises(ValueError):
        evaluate_cached(data_path, ckpt, batch_size=2, seq_len=4, device="cpu", max_steps=-1)


def test_evaluate_runtime_errors(tmp_path):
    data_path = tmp_path / "data.pt"
    torch.save(torch.arange(10), data_path)
    config = ModelConfig(hidden_dim=8, num_layers=1, max_seq_len=4)
    model = LFMForCausalLM(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ckpt = tmp_path / "ckpt.pt"
    save_checkpoint(ckpt, model, optimizer, config, ByteTokenizer())
    from lfm import evaluate

    with pytest.raises(RuntimeError):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(LFMForCausalLM, "forward", lambda self, tokens, targets=None: (None, None))
            evaluate.evaluate_cached(data_path, ckpt, batch_size=2, seq_len=4, device="cpu", max_steps=0)

    with pytest.raises(RuntimeError):
        with pytest.MonkeyPatch.context() as mp:
            empty = torch.utils.data.TensorDataset(torch.empty(0, 1), torch.empty(0, 1))
            mp.setattr(evaluate, "build_dataset", lambda *_args, **_kwargs: empty)
            evaluate.evaluate_cached(data_path, ckpt, batch_size=2, seq_len=4, device="cpu", max_steps=0)
