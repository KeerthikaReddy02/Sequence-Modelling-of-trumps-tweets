"""Lightweight preprocessing and tokenization for pre-trained causal LMs.

Key difference from the GRU pipeline:
  - NO lowercasing and NO private-use ``CAP_TOKEN`` / ``ALLCAP_TOKEN`` markers.
    Pre-trained subword tokenizers encode casing, punctuation, and whole words
    natively; replacing capitals with ``\\uE003`` / ``\\uE004`` creates
    out-of-distribution tokens that degrade pre-trained embeddings.
  - Appends ``tokenizer.eos_token`` so generation learns natural post endings.
  - Dynamic batch padding (via ``DataCollatorForLanguageModeling(mlm=False)``)
    or optional sequence packing instead of padding every post to 3,225 chars.
"""

from __future__ import annotations

import re
from typing import Dict, List

import pandas as pd

_URL_RE = re.compile(r"http\S+|www\.\S+")
_MENTION_RE = re.compile(r"@\w+")
_WS_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Apply lightweight, casing-preserving cleaning to a single post."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    text = _URL_RE.sub("", text)
    text = _MENTION_RE.sub("", text)
    text = _WS_RE.sub(" ", text).strip()
    return text


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean ``df['text']`` while preserving capitalization and drop empty rows."""
    out = df.copy()
    out["text"] = out["text"].astype(str).map(clean_text)
    out = out[out["text"] != ""].reset_index(drop=True)
    return out


def load_tokenizer(model_id: str):
    """Load a Hugging Face tokenizer configured for causal LM training."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def compute_token_length_stats(texts: List[str], tokenizer) -> Dict[str, float]:
    """Summarize subword token lengths (useful for choosing ``max_seq_len``)."""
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


def _pack_token_chunks(
    token_id_lists: List[List[int]],
    block_size: int,
) -> Dict[str, List[List[int]]]:
    """Concatenate tokenized posts and slice into contiguous ``block_size`` chunks."""
    flat: List[int] = []
    for ids in token_id_lists:
        flat.extend(ids)
    total_len = (len(flat) // block_size) * block_size
    if total_len == 0:
        return {"input_ids": [], "attention_mask": []}
    chunks = [flat[i : i + block_size] for i in range(0, total_len, block_size)]
    masks = [[1] * block_size for _ in chunks]
    return {"input_ids": chunks, "attention_mask": masks}


def build_hf_dataset(
    df: pd.DataFrame,
    tokenizer,
    max_seq_len: int = 512,
    pack_sequences: bool = False,
):
    """Tokenize a cleaned DataFrame into a Hugging Face ``Dataset``.

    Each post has ``tokenizer.eos_token`` appended so the model learns when a
    tweet/post ends. Labels are created automatically by
    ``DataCollatorForLanguageModeling(mlm=False)`` with ``-100`` on pads.
    """
    from datasets import Dataset

    eos = tokenizer.eos_token or ""
    texts = [f"{t}{eos}" for t in df["text"].tolist()]

    if pack_sequences:
        encoded = tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]
        packed = _pack_token_chunks(encoded, block_size=max_seq_len)
        return Dataset.from_dict(packed)

    ds = Dataset.from_dict({"text": texts})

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
