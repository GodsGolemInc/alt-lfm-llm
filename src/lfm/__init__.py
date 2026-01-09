"""LFM-inspired minimal model implementation."""

from .config import ModelConfig
from .model import LFMModel
from .multimodal import ModalConnector, prepend_modal_tokens

__all__ = ["ModelConfig", "LFMModel", "ModalConnector", "prepend_modal_tokens"]
__version__ = "0.0.1"
