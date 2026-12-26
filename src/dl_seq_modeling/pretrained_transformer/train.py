"""Full fine-tuning script for pre-trained causal transformers.

Examples:
    python -m dl_seq_modeling.pretrained_transformer.train --preset distilgpt2
    python -m dl_seq_modeling.pretrained_transformer.train --preset smollm2_360m
"""

from __future__ import annotations

import argparse
import inspect
import json
import random
import time
from pathlib import Path
from typing import Dict

import numpy as np

from dl_seq_modeling.dataset import get_temporal_slices, load_splits

from .config import RunConfig, detect_precision, get_preset
from .evaluate import evaluate_temporal_slices
from .preprocess import (
    build_hf_dataset,
    clean_dataframe,
    compute_token_length_stats,
    load_tokenizer,
    make_data_collator,
)


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _save_metrics(metrics: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def run_training(cfg: RunConfig) -> Dict:
    """Run zero-shot eval, full fine-tuning, test eval, and save model + metrics."""
    import torch
    from transformers import AutoModelForCausalLM, Trainer, TrainingArguments

    set_seed(cfg.seed)
    out_dir = cfg.output_path
    out_dir.mkdir(parents=True, exist_ok=True)
    best_model_dir = out_dir / "best_model"

    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    precision = detect_precision(cfg.precision)
    print(f"[{cfg.run_name}] model={cfg.model_id} | device={device} | precision={precision}")

    raw_splits = load_splits(csv_path=cfg.csv_path, seed=cfg.seed)
    train_df = clean_dataframe(raw_splits["train"])
    val_df = clean_dataframe(raw_splits["val"])
    test_df = clean_dataframe(raw_splits["test"])
    test_slices = get_temporal_slices(test_df, cutoff_year=2020)

    tokenizer = load_tokenizer(cfg.model_id)
    tok_stats = compute_token_length_stats(train_df["text"].tolist(), tokenizer)
    print(f"[{cfg.run_name}] train token stats: {tok_stats}")

    train_ds = build_hf_dataset(train_df, tokenizer, cfg.max_seq_len)
    val_ds = build_hf_dataset(val_df, tokenizer, cfg.max_seq_len)
    data_collator = make_data_collator(tokenizer)

    # Load fp32 weights unless bf16 is active; transformers v5 defaults to checkpoint dtype (bf16 for SmolLM2).
    load_kwargs = {}
    if not precision["bf16"]:
        fm_params = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
        load_kwargs["dtype" if "dtype" in fm_params else "torch_dtype"] = torch.float32
    model = AutoModelForCausalLM.from_pretrained(cfg.model_id, **load_kwargs)
    model.config.pad_token_id = tokenizer.pad_token_id
    if cfg.gradient_checkpointing:
        model.config.use_cache = False
        model.gradient_checkpointing_enable()

    model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"[{cfg.run_name}] Running zero-shot test evaluation...")
    zeroshot_test = evaluate_temporal_slices(
        model, tokenizer, test_slices, device=device,
        max_seq_len=cfg.max_seq_len, batch_size=cfg.per_device_eval_batch_size,
    )
    print(f"[{cfg.run_name}] Zero-shot BPC (full): {zeroshot_test['full']['bpc']:.4f}")

    # Compatibility for transformers v4 vs v5 argument names.
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    compat_kwargs = (
        {"warmup_ratio": cfg.warmup_ratio}
        if "warmup_ratio" in ta_params
        else {"warmup_steps": cfg.warmup_ratio}
    )
    if "train_sampling_strategy" in ta_params:
        compat_kwargs["train_sampling_strategy"] = "group_by_length"
    elif "group_by_length" in ta_params:
        compat_kwargs["group_by_length"] = True

    training_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=cfg.num_epochs,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        **compat_kwargs,
        lr_scheduler_type=cfg.lr_scheduler_type,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        max_grad_norm=cfg.max_grad_norm,
        eval_strategy="steps",
        eval_steps=cfg.eval_steps,
        save_strategy="steps",
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        logging_steps=cfg.logging_steps,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=precision["bf16"],
        fp16=precision["fp16"],
        report_to="none",
        seed=cfg.seed,
        data_seed=cfg.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    train_result = trainer.train()
    train_seconds = time.perf_counter() - t0
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated() / (1024 ** 2))
        if device.type == "cuda"
        else None
    )

    print(f"[{cfg.run_name}] Running fine-tuned test evaluation...")
    finetuned_test = evaluate_temporal_slices(
        trainer.model, tokenizer, test_slices, device=device,
        max_seq_len=cfg.max_seq_len, batch_size=cfg.per_device_eval_batch_size,
    )
    print(f"[{cfg.run_name}] Fine-tuned BPC (full): {finetuned_test['full']['bpc']:.4f}")

    best_model_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(best_model_dir))
    tokenizer.save_pretrained(str(best_model_dir))

    metrics = {
        "config": cfg.to_dict(),
        "precision": precision,
        "device": str(device),
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "train_seconds": float(train_seconds),
        "train_minutes": float(train_seconds / 60.0),
        "peak_vram_mb": peak_vram_mb,
        "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "train_token_stats": tok_stats,
        "best_val_loss": trainer.state.best_metric,
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "train_summary": dict(train_result.metrics),
        "log_history": list(trainer.state.log_history),
        "zeroshot_test": zeroshot_test,
        "finetuned_test": finetuned_test,
    }
    _save_metrics(metrics, out_dir / "metrics.json")
    print(f"[{cfg.run_name}] Saved metrics -> {out_dir / 'metrics.json'}")
    return metrics


def parse_args() -> RunConfig:
    parser = argparse.ArgumentParser(description="Fine-tune a pre-trained causal LM on Trump posts.")
    parser.add_argument("--preset", type=str, default="distilgpt2")
    parser.add_argument("--csv-path", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max-seq-len", type=int, default=None)
    args = parser.parse_args()

    cfg = get_preset(args.preset)
    if args.csv_path:
        cfg.csv_path = args.csv_path
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.epochs is not None:
        cfg.num_epochs = args.epochs
    if args.lr is not None:
        cfg.learning_rate = args.lr
    if args.max_seq_len is not None:
        cfg.max_seq_len = args.max_seq_len
    return cfg


if __name__ == "__main__":
    run_training(parse_args())
