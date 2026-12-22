"""Pre-trained causal Transformer fine-tuning and evaluation package.

Supports ``distilbert/distilgpt2`` (fast 2019 anti-leakage control) and
``HuggingFaceTB/SmolLM2-360M`` / ``HuggingFaceTB/SmolLM2-1.7B`` (modern base
models) on the exact same year-stratified splits used by the tuned GRU.
"""

from .config import MODEL_PRESETS, RunConfig, get_preset

__all__ = ["MODEL_PRESETS", "RunConfig", "get_preset"]
