import runpy
import sys

import torch
import pytest

from lfm.cli import build_arg_parser, main, train_loop
from lfm.checkpoint import load_checkpoint
from lfm.data import ByteDataset
from lfm.tokenizer import ByteTokenizer


def test_byte_tokenizer_roundtrip():
    tokenizer = ByteTokenizer()
    text = "Hello, LFM!"
    ids = tokenizer.encode(text)
    assert tokenizer.decode(ids) == text
    assert tokenizer.vocab_size == 256


def test_byte_dataset_shapes():
    data = list(range(20))
    dataset = ByteDataset(data, block_size=5)
    x, y = dataset[0]
    assert x.shape == (5,)
    assert y.shape == (5,)
    assert len(dataset) == 15


def test_byte_dataset_errors():
    with pytest.raises(ValueError):
        ByteDataset([1, 2], block_size=0)
    with pytest.raises(ValueError):
        ByteDataset([1, 2, 3], block_size=3)
    dataset = ByteDataset(list(range(10)), block_size=4)
    with pytest.raises(IndexError):
        _ = dataset[10]


def test_train_loop_and_argparse(tmp_path):
    text_path = tmp_path / "sample.txt"
    text_path.write_text("abcdefg" * 10, encoding="utf-8")
    ckpt_path = tmp_path / "checkpoint.pt"
    loss = train_loop(
        text=text_path.read_text(encoding="utf-8"),
        epochs=1,
        batch_size=2,
        seq_len=4,
        lr=1e-3,
        device="cpu",
        max_steps=1,
        seed=0,
        save=ckpt_path,
    )
    assert isinstance(loss, float)
    assert ckpt_path.exists()
    loss_full = train_loop(
        text=text_path.read_text(encoding="utf-8"),
        epochs=1,
        batch_size=2,
        seq_len=4,
        lr=1e-3,
        device="cpu",
        max_steps=0,
        seed=0,
        resume=ckpt_path,
        save=ckpt_path,
    )
    assert isinstance(loss_full, float)
    parser = build_arg_parser()
    args = parser.parse_args(["--text", str(text_path), "--max-steps", "1"])
    assert args.text == text_path
    assert main(["--text", str(text_path), "--max-steps", "1"]) == 0
    argv = ["lfm.cli", "--text", str(text_path), "--max-steps", "1"]
    with pytest.raises(SystemExit):
        sys.argv = argv
        runpy.run_module("lfm.cli", run_name="__main__")


def test_train_loop_errors():
    text = "abcdefg" * 5
    with pytest.raises(ValueError):
        train_loop(text=text, epochs=0, batch_size=2, seq_len=4, lr=1e-3, device="cpu")
    with pytest.raises(ValueError):
        train_loop(text=text, epochs=1, batch_size=0, seq_len=4, lr=1e-3, device="cpu")
    with pytest.raises(ValueError):
        train_loop(text=text, epochs=1, batch_size=2, seq_len=1, lr=1e-3, device="cpu")
    with pytest.raises(ValueError):
        train_loop(text=text, epochs=1, batch_size=2, seq_len=4, lr=0.0, device="cpu")
    with pytest.raises(ValueError):
        train_loop(text=text, epochs=1, batch_size=2, seq_len=4, lr=1e-3, device="cpu", max_steps=-1)


def test_load_checkpoint_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "missing.pt", None, None)
