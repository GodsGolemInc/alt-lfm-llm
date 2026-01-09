from __future__ import annotations

import torch
from torch.utils.data import Dataset


class ByteDataset(Dataset):
    def __init__(self, data: list[int], block_size: int) -> None:
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        if len(data) < block_size + 1:
            raise ValueError("data must be longer than block_size")
        self.data = torch.tensor(data, dtype=torch.long)
        self.block_size = block_size

    def __len__(self) -> int:
        return self.data.numel() - self.block_size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if idx < 0 or idx >= len(self):
            raise IndexError("index out of range")
        x = self.data[idx : idx + self.block_size]
        y = self.data[idx + 1 : idx + 1 + self.block_size]
        return x, y
