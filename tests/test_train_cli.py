import runpy
import sys
from unittest import mock

import pytest
import torch

from lfm.config import ModelConfig
from lfm.dataset_cli import tokenize_file
from lfm.train_cli import apply_overrides, build_arg_parser, build_dataset, load_overrides, train_cached


def test_build_dataset(tmp_path):
    text_path = tmp_path / "data.txt"
    text_path.write_text("abcdefg" * 5, encoding="utf-8")
    data_path = tmp_path / "data.pt"
    tokenize_file(text_path, data_path)

    dataset = build_dataset(data_path, seq_len=4)
    x, y = dataset[0]
    assert x.shape[0] == 4
    assert y.shape[0] == 4

    with pytest.raises(ValueError):
        build_dataset(data_path, seq_len=1000)

    bad_path = tmp_path / "bad.pt"
    torch.save(torch.zeros(2, 2), bad_path)
    with pytest.raises(ValueError):
        build_dataset(bad_path, seq_len=2)


def test_train_cached_and_cli(tmp_path):
    text_path = tmp_path / "data.txt"
    text_path.write_text("abcdefg" * 10, encoding="utf-8")
    data_path = tmp_path / "data.pt"
    tokenize_file(text_path, data_path)

    loss = train_cached(
        data_path=data_path,
        epochs=1,
        batch_size=2,
        seq_len=4,
        lr=1e-3,
        device="cpu",
        max_steps=1,
        seed=0,
        save=None,
        resume=None,
        log_every=0,
        grad_clip=None,
        progress=False,
        metrics=None,
        run_id=None,
    )
    assert isinstance(loss, float)
    ckpt_path = tmp_path / "ckpt.pt"
    loss_full = train_cached(
        data_path=data_path,
        epochs=1,
        batch_size=2,
        seq_len=4,
        lr=1e-3,
        device="cpu",
        max_steps=0,
        seed=0,
        save=ckpt_path,
        resume=None,
        log_every=0,
        grad_clip=1.0,
        progress=False,
        metrics=None,
        run_id=None,
    )
    assert isinstance(loss_full, float)
    assert ckpt_path.exists()
    loss_resume = train_cached(
        data_path=data_path,
        epochs=1,
        batch_size=2,
        seq_len=4,
        lr=1e-3,
        device="cpu",
        max_steps=1,
        seed=0,
        save=ckpt_path,
        resume=ckpt_path,
        log_every=0,
        grad_clip=None,
        progress=False,
        metrics=None,
        run_id=None,
    )
    assert isinstance(loss_resume, float)

    parser = build_arg_parser()
    args = parser.parse_args(["--data", str(data_path), "--progress", "--run-id", "exp1"])
    assert args.data == data_path
    assert args.progress is True
    assert args.run_id == "exp1"

    argv = ["lfm.train_cli", "--data", str(data_path), "--max-steps", "1"]
    with pytest.raises(SystemExit):
        sys.argv = argv
        runpy.run_module("lfm.train_cli", run_name="__main__")

    metrics_path = tmp_path / "metrics.jsonl"
    with mock.patch("builtins.print") as fake_print:
        train_cached(
            data_path=data_path,
            epochs=1,
            batch_size=2,
            seq_len=4,
            lr=1e-3,
            device="cpu",
            max_steps=1,
            seed=0,
            save=None,
            resume=None,
            log_every=1,
            grad_clip=None,
            progress=True,
            metrics=metrics_path,
            run_id="exp1",
        )
        assert fake_print.called
    assert metrics_path.exists()


def test_train_cached_errors(tmp_path):
    data_path = tmp_path / "data.pt"
    torch.save(torch.arange(20), data_path)
    with pytest.raises(ValueError):
        train_cached(data_path, epochs=0, batch_size=2, seq_len=4, lr=1e-3, device="cpu", max_steps=0, seed=0)
    with pytest.raises(ValueError):
        train_cached(data_path, epochs=1, batch_size=0, seq_len=4, lr=1e-3, device="cpu", max_steps=0, seed=0)
    with pytest.raises(ValueError):
        train_cached(data_path, epochs=1, batch_size=2, seq_len=1, lr=1e-3, device="cpu", max_steps=0, seed=0)
    with pytest.raises(ValueError):
        train_cached(data_path, epochs=1, batch_size=2, seq_len=4, lr=0.0, device="cpu", max_steps=0, seed=0)
    with pytest.raises(ValueError):
        train_cached(data_path, epochs=1, batch_size=2, seq_len=4, lr=1e-3, device="cpu", max_steps=-1, seed=0)
    with pytest.raises(ValueError):
        train_cached(data_path, epochs=1, batch_size=2, seq_len=4, lr=1e-3, device="cpu", max_steps=0, seed=0, log_every=-1)
    with pytest.raises(ValueError):
        train_cached(data_path, epochs=1, batch_size=2, seq_len=4, lr=1e-3, device="cpu", max_steps=0, seed=0, log_every=0, grad_clip=0.0)


def test_load_overrides(tmp_path):
    config = ModelConfig(hidden_dim=8, num_layers=1, max_seq_len=8)
    path = tmp_path / "config.json"
    config.save_json(path)
    overrides = load_overrides(path)
    assert overrides["hidden_dim"] == 8
    assert load_overrides(None) == {}
    merged = apply_overrides({"epochs": 1, "seq_len": 4}, {"epochs": 2, "extra": 9, "seq_len": None})
    assert merged["epochs"] == 2
    assert merged["seq_len"] == 4
