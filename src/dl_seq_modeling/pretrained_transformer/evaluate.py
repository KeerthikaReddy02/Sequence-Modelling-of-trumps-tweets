"""Evaluation metrics enabling fair comparison against the character-level GRU.

Raw subword perplexity and accuracy are NOT directly comparable to a
character-level GRU because subword vocabularies (~50k tokens) predict ~3-5
characters per step while the GRU predicts 1 of 496 characters per step.

Instead, this module computes:
  - **Bits Per Character (BPC)** and **Bits Per Byte (BPB)** over the exact
    same test texts (with temporal slices ``pre_2020`` vs ``post_2020``).
  - **Lexical diversity** (``distinct-1/2/3``) and **repetition rate**.
  - **Optional authorship score** using a trained TF-IDF + LogisticRegression
    classifier matching ``src/dl_seq_modeling/models/classification_model.ipynb``.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, Iterable, List

import pandas as pd


def compute_bpc_bpb(
    model,
    tokenizer,
    texts: List[str],
    device,
    max_seq_len: int = 512,
    batch_size: int = 8,
) -> Dict[str, float]:
    """Compute exact NLL, BPC (bits/char), BPB (bits/UTF-8 byte), and token PPL.

    Each post is tokenized with ``eos_token`` appended and scored with
    next-token cross-entropy summed over all valid (non-pad) target tokens.
    """
    import torch
    import torch.nn.functional as F

    model.eval()
    eos = tokenizer.eos_token or ""

    total_nll_nats = 0.0
    total_target_tokens = 0
    total_chars = 0
    total_bytes = 0
    total_truncated_posts = 0

    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            raw_batch = texts[start : start + batch_size]
            batch_with_eos = [f"{t}{eos}" for t in raw_batch]

            # Track exact raw character/byte counts for the evaluated text slice
            enc = tokenizer(
                batch_with_eos,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_seq_len,
                add_special_tokens=False,
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)

            # Count chars/bytes of the text actually covered by truncated tokens
            for i, raw_text in enumerate(raw_batch):
                full_len = len(tokenizer.encode(batch_with_eos[i], add_special_tokens=False))
                if full_len > max_seq_len:
                    total_truncated_posts += 1
                    decoded = tokenizer.decode(
                        input_ids[i][attention_mask[i].bool()],
                        skip_special_tokens=True,
                    )
                    total_chars += max(len(decoded), 1)
                    total_bytes += max(len(decoded.encode("utf-8")), 1)
                else:
                    total_chars += max(len(raw_text), 1)
                    total_bytes += max(len(raw_text.encode("utf-8")), 1)

            # Only autocast to bf16 on Ampere+ (cc >= 8). fp16 can overflow
            # bf16-pretrained models such as SmolLM2 and produce NaN BPC.
            use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
            with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            # Manual shift with sum reduction for exact corpus-level BPC
            shift_logits = outputs.logits[:, :-1, :].float().contiguous()
            shift_labels = input_ids[:, 1:].contiguous()
            shift_mask = attention_mask[:, 1:].contiguous()

            labels = shift_labels.masked_fill(shift_mask == 0, -100)
            loss_sum = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                labels.view(-1),
                ignore_index=-100,
                reduction="sum",
            )
            total_nll_nats += float(loss_sum.item())
            total_target_tokens += int(shift_mask.sum().item())

    # Guard against empty inputs
    if total_target_tokens == 0 or total_chars == 0:
        return {}

    avg_nll_per_token = total_nll_nats / total_target_tokens
    bpc = (total_nll_nats / math.log(2.0)) / total_chars
    bpb = (total_nll_nats / math.log(2.0)) / total_bytes
    return {
        "num_posts": int(len(texts)),
        "truncated_posts": int(total_truncated_posts),
        "total_tokens": int(total_target_tokens),
        "total_chars": int(total_chars),
        "total_bytes": int(total_bytes),
        "token_nll_nats": float(avg_nll_per_token),
        "token_perplexity": float(math.exp(min(avg_nll_per_token, 50.0))),
        "bpc": float(bpc),
        "bpb": float(bpb),
    }


def evaluate_temporal_slices(
    model,
    tokenizer,
    slices: Dict[str, pd.DataFrame],
    device,
    max_seq_len: int = 512,
    batch_size: int = 8,
) -> Dict[str, Dict[str, float]]:
    """Run ``compute_bpc_bpb`` on ``full``, ``pre_2020``, and ``post_2020`` slices."""
    results: Dict[str, Dict[str, float]] = {}
    for slice_name, frame in slices.items():
        if len(frame) == 0:
            continue
        results[slice_name] = compute_bpc_bpb(
            model=model,
            tokenizer=tokenizer,
            texts=frame["text"].tolist(),
            device=device,
            max_seq_len=max_seq_len,
            batch_size=batch_size,
        )
    return results


def distinct_n(texts: Iterable[str], n: int = 2) -> float:
    """Compute corpus-level distinct-n (unique n-grams / total n-grams)."""
    total = 0
    unique = set()
    for text in texts:
        tokens = text.split()
        if len(tokens) < n:
            continue
        for i in range(len(tokens) - n + 1):
            unique.add(tuple(tokens[i : i + n]))
            total += 1
    return float(len(unique) / total) if total > 0 else 0.0


def repetition_rate(texts: Iterable[str], n: int = 3) -> float:
    """Fraction of generated n-grams that repeat within the same sample."""
    repeated = 0
    total = 0
    for text in texts:
        tokens = text.split()
        if len(tokens) < n:
            continue
        counts = Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))
        total += sum(counts.values())
        repeated += sum(c - 1 for c in counts.values() if c > 1)
    return float(repeated / total) if total > 0 else 0.0


def summarize_generations(texts: List[str]) -> Dict[str, float]:
    """Compute lightweight diversity/length diagnostics on generated posts."""
    if not texts:
        return {}
    lengths = [len(t.split()) for t in texts]
    return {
        "num_samples": int(len(texts)),
        "avg_words": float(sum(lengths) / len(lengths)),
        "distinct_1": distinct_n(texts, n=1),
        "distinct_2": distinct_n(texts, n=2),
        "distinct_3": distinct_n(texts, n=3),
        "rep_rate_3gram": repetition_rate(texts, n=3),
    }


def score_with_authorship_classifier(
    texts: List[str],
    vectorizer,
    classifier,
    trump_class_index: int = 1,
) -> Dict[str, float]:
    """Score generated samples with a fitted TF-IDF + LogisticRegression classifier."""
    if not texts:
        return {}
    X = vectorizer.transform(texts)
    probs = classifier.predict_proba(X)[:, trump_class_index]
    preds = (probs >= 0.5).astype(int)
    return {
        "trump_pred_rate": float(preds.mean()),
        "mean_trump_prob": float(probs.mean()),
    }
