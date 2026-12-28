"""sft-forge: CPU-friendly supervised fine-tuning toolkit."""

from sft_forge.eval import PerplexityReport, evaluate_perplexity
from sft_forge.masking import IGNORE_INDEX, build_labels, mask_stats
from sft_forge.model import ModelConfig, SFTTransformer
from sft_forge.packing import PackingReport, pack_examples
from sft_forge.templates import (
    EncodedConversation,
    available_templates,
    encode_conversation,
    register_template,
    render_conversation,
)
from sft_forge.tokenizer import ByteTokenizer
from sft_forge.trainer import TrainConfig, train_sft

__version__ = "0.1.0"

__all__ = [
    "IGNORE_INDEX",
    "ByteTokenizer",
    "EncodedConversation",
    "ModelConfig",
    "PackingReport",
    "PerplexityReport",
    "SFTTransformer",
    "TrainConfig",
    "available_templates",
    "build_labels",
    "encode_conversation",
    "evaluate_perplexity",
    "mask_stats",
    "pack_examples",
    "register_template",
    "render_conversation",
    "train_sft",
]
