from pathlib import Path

import torch

from lfm.dataset_cli import tokenize_file
from lfm.train_cli import train_cached


def main() -> None:
    text_path = Path("example.txt")
    data_path = Path("example.pt")
    torch.manual_seed(0)
    text_path.write_text("hello world " * 50, encoding="utf-8")
    tokenize_file(text_path, data_path)
    train_cached(
        data_path=data_path,
        epochs=1,
        batch_size=2,
        seq_len=8,
        lr=1e-3,
        device="cpu",
        max_steps=5,
        seed=0,
        save=None,
        resume=None,
    )


if __name__ == "__main__":
    main()
