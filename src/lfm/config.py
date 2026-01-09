from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Iterable, Tuple


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 256
    hidden_dim: int = 128
    num_layers: int = 4
    num_heads: int = 4
    num_kv_groups: int = 2
    ffn_dim: int = 256
    conv_kernel: int = 3
    conv_layers: Tuple[int, ...] = field(default_factory=lambda: (0, 2))
    max_seq_len: int = 128
    rope_theta: float = 10000.0

    def is_conv_layer(self, layer_idx: int) -> bool:
        return layer_idx in self.conv_layers

    def validate(self) -> None:
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if self.num_heads % self.num_kv_groups != 0:
            raise ValueError("num_heads must be divisible by num_kv_groups")
        if self.conv_kernel % 2 == 0:
            raise ValueError("conv_kernel should be odd for symmetric padding")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        if "conv_layers" in data and isinstance(data["conv_layers"], list):
            data = dict(data)
            data["conv_layers"] = tuple(data["conv_layers"])
        return cls(**data)

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, sort_keys=True)

    @classmethod
    def load_json(cls, path: Path) -> "ModelConfig":
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        return cls.from_dict(data)
