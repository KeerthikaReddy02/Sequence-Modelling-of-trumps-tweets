"""Cleaning and subword tokenisation for pre-trained causal language models.

Removes URLs, @mentions, and extra whitespace while keeping original casing,
because pre-trained BPE tokenisers handle capitals natively.
"""

from __future__ import annotations

import re
from typing import Dict, List

import pandas as pd

_URL_RE = re.compile(r"http\S+|www\.\S+")
_MENTION_RE = re.compile(r"@\w+")
_WS_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Clean one post while preserving capitalisation."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    text = _URL_RE.sub("", text)
    text = _MENTION_RE.sub("", text)
    return _WS_RE.sub(" ", text).strip()


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean df['text'] and drop rows that become empty."""
    out = df.copy()
    out["text"] = out["text"].astype(str).map(clean_text)
    return out[out["text"] != ""].reset_index(drop=True)


def load_tokenizer(model_id: str):
    """Load a Hugging Face tokeniser configured for causal LM training."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def compute_token_length_stats(texts: List[str], tokenizer) -> Dict[str, float]:
    """Summarise subword token lengths across a list of posts."""
    import numpy as np

    lengths = np.array([len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]])
    if len(lengths) == 0:
        return {}
    return {
        "count": int(len(lengths)),
        "min": int(lengths.min()),
        "mean": float(lengths.mean()),
        "median": float(np.median(lengths)),
        "p95": float(np.percentile(lengths, 95)),
        "p99": float(np.percentile(lengths, 99)),
        "max": int(lengths.max()),
        "total_tokens": int(lengths.sum()),
    }


def build_hf_dataset(df: pd.DataFrame, tokenizer, max_seq_len: int = 512):
    """Tokenise cleaned posts with an appended EOS token (padded per batch later)."""
    from datasets import Dataset

    eos = tokenizer.eos_token or ""
    ds = Dataset.from_dict({"text": [f"{t}{eos}" for t in df["text"].tolist()]})

    def _tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_seq_len,
            padding=False,
            add_special_tokens=False,
        )

    return ds.map(_tokenize, batched=True, remove_columns=["text"])


def make_data_collator(tokenizer):
    """Return a dynamic-padding causal LM collator (masks pad labels with -100)."""
    from transformers import DataCollatorForLanguageModeling

    return DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
