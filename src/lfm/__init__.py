"""LFM-inspired minimal model implementation."""

from .config import ModelConfig
from .data import ByteDataset
from .model import LFMForCausalLM, LFMModel
from .multimodal import ModalConnector, prepend_modal_tokens
from .tokenizer import ByteTokenizer
from .train import load_checkpoint, save_checkpoint, train_step

__all__ = [
    "ByteDataset",
    "ByteTokenizer",
    "ModelConfig",
    "LFMModel",
    "LFMForCausalLM",
    "ModalConnector",
    "prepend_modal_tokens",
    "load_checkpoint",
    "save_checkpoint",
    "train_step",
]
__version__ = "0.0.4"
