"""LFM-inspired minimal model implementation."""

from .config import ModelConfig
from .model import LFMForCausalLM, LFMModel
from .train import train_step
from .multimodal import ModalConnector, prepend_modal_tokens

__all__ = [
    "ModelConfig",
    "LFMModel",
    "LFMForCausalLM",
    "ModalConnector",
    "prepend_modal_tokens",
    "train_step",
]
__version__ = "0.0.2"
