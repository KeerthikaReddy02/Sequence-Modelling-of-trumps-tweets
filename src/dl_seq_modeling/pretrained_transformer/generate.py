"""Standardized tweet/post generation script for saved Transformer checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from .config import DEFAULT_BENCHMARK_PROMPTS


def load_for_generation(model_dir: str | Path, is_lora: bool = False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_dir = Path(model_dir)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if is_lora:
        from peft import AutoPeftModelForCausalLM

        model = AutoPeftModelForCausalLM.from_pretrained(str(model_dir))
    else:
        model = AutoModelForCausalLM.from_pretrained(str(model_dir))

    model.to(device).eval()
    return model, tokenizer, device


def generate_samples(
    model,
    tokenizer,
    device,
    prompts: List[str] = DEFAULT_BENCHMARK_PROMPTS,
    temperatures: List[float] = (0.4, 0.7, 0.9),
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    max_new_tokens: int = 120,
    seed: int = 42,
) -> List[Dict]:
    """Generate continuations across prompts and temperatures."""
    import torch

    records: List[Dict] = []
    for temp in temperatures:
        for i, prompt in enumerate(prompts):
            torch.manual_seed(seed + i)
            if prompt:
                inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
            else:
                bos = tokenizer.bos_token_id or tokenizer.eos_token_id
                inputs = {
                    "input_ids": torch.tensor([[bos]], device=device),
                    "attention_mask": torch.tensor([[1]], device=device),
                }

            with torch.no_grad():
                out_ids = model.generate(
                    **inputs,
                    do_sample=True,
                    temperature=float(temp),
                    top_p=float(top_p),
                    repetition_penalty=float(repetition_penalty),
                    max_new_tokens=int(max_new_tokens),
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                )

            text = tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()
            records.append(
                {
                    "prompt": prompt,
                    "temperature": float(temp),
                    "top_p": float(top_p),
                    "repetition_penalty": float(repetition_penalty),
                    "generated_text": text,
                }
            )
    return records


def save_jsonl(records: List[Dict], output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate benchmark samples from a saved model.")
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--output-jsonl", type=str, required=True)
    parser.add_argument("--is-lora", action="store_true")
    parser.add_argument("--temperatures", type=float, nargs="+", default=[0.4, 0.7, 0.9])
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    model, tokenizer, device = load_for_generation(args.model_dir, is_lora=args.is_lora)
    records = generate_samples(
        model,
        tokenizer,
        device,
        temperatures=args.temperatures,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
    )
    out_path = save_jsonl(records, args.output_jsonl)
    print(f"Saved {len(records)} generated samples -> {out_path}")


if __name__ == "__main__":
    main()
