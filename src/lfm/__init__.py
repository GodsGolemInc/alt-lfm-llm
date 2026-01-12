"""LFM-inspired minimal model implementation."""

from .checkpoint import get_format_version, load_checkpoint, load_config_from_checkpoint, save_checkpoint
from .config import ModelConfig
from .data import ByteDataset
from .dataset_cli import tokenize_file
from .evaluate import evaluate_cached
from .clean import clean_log
from .inspect import inspect_checkpoint
from .migrate import migrate_checkpoint
from .metrics import append_metric
from .report import summarize_log
from .model import LFMForCausalLM, LFMModel
from .train_cli import train_cached
from .multimodal import ModalConnector, prepend_modal_tokens
from .sample import sample_stream, sample_text
from .tokenizer import ByteTokenizer
from .train import train_step

__all__ = [
    "ByteDataset",
    "ByteTokenizer",
    "ModelConfig",
    "tokenize_file",
    "evaluate_cached",
    "clean_log",
    "get_format_version",
    "inspect_checkpoint",
    "migrate_checkpoint",
    "append_metric",
    "summarize_log",
    "train_cached",
    "LFMModel",
    "LFMForCausalLM",
    "ModalConnector",
    "prepend_modal_tokens",
    "sample_stream",
    "sample_text",
    "load_checkpoint",
    "load_config_from_checkpoint",
    "save_checkpoint",
    "train_step",
]
__version__ = "0.0.19"
