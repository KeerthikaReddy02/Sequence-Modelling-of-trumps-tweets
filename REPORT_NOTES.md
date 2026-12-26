# Report notes

Quick reference of exact figures, tables, and caveats for the final report. For the step-by-step narrative walkthrough, see `LLM_FINETUNING_EXPLANATION.md`.

## Datasets and splits

- `src/dl_seq_modeling/dataset/combined_tweets.csv`: Twitter (2009–2021, `fschlatt/trump-tweets`) merged with Truth Social (2022–2025, `djt_posts_dec2025-selected-columns.csv`).
- Raw rows: 88,666. Non-retweets (2009–2025): 73,044 (40,310 before 2020; 32,734 from 2020 onwards).
- Year-stratified 80/10/10 split (`seed=42`, zero ID overlap, chronologically sorted per split):
  - 2009–2021 subset: 37,349 train / 4,669 val / 4,676 test (46,694 total).
  - 2009–2025 combined: 58,428 train / 7,303 val / 7,313 test (73,044 total).
  - 2009–2025 after cleaning (1,497 empty link/mention posts dropped): 57,222 train / 7,163 val / 7,162 test (71,547 total).
- Cleaned post length stats (chars): min 1, median 100, p95 438, p99 848, max 2,933 (22 posts exceed 2,000 chars).
- Train subword token stats (57,222 posts):
  - `distilgpt2`: mean 34.4, median 25.0, p95 103, p99 197, max 918, total 1,968,973 tokens.
  - `SmolLM2-360M`: mean 36.0, median 26.0, p95 106, p99 202, max 664, total 2,059,055 tokens.
- Side authorship classifier (`classification_model.ipynb`): balanced 44,593 Trump + 44,593 other political tweets (`Jacobvs/PoliticalTweets`), TF-IDF 1–2 grams (`min_df=2`, 167,406 features) + logistic regression (`C=1.0`), test accuracy / macro F1 0.94 (17,838 test rows).

## Preprocessing ablations (5-seed mean val BPC)

From `data-processing-experiments.ipynb` and `Data preprocessing.docx` (`BaselineLSTM`, seeds 42, 123, 456, 789, 2026):

- Baseline (remove retweets, URLs, extra spaces): 2.0776
- Add `@` mention removal + lowercase with capital marker: 1.9690
- Add year-stratified split (2009–2021): 1.9105
- Add 2022–2025 Truth Social posts: 1.8302
- Rejected or neutral: Unicode normalisation (not significant), hashtag removal/tokenisation (worse or not significant), pure lowercasing (erases stylistic capitalisation), HTML entity decoding (2.0788 vs 2.0776).

## Preprocessing and tokenisation across experiments

| Experiment | Data | Split | URLs & mentions | Casing | Tokenisation (vocab) | Seq length |
|---|---|---|---|---|---|---|
| Raw RNN / Transformer | 2009–2021 (with retweets) | Random 80/10/10 | Kept | Original | Char (734 / 696) | Fixed 318 |
| Ablation LSTM | 2009–2021 / 2025 | Sequential then yearly | Deleted | Tested variants | Char stream (469) | Streamed |
| Clean RNN / Transformer | 2009–2021 (46,694) | Year-stratified | Deleted | 1 marker (`CAP_TOKEN`, 2+ caps) | Char (358) | Fixed 318 |
| Tuned GRU | 2009–2025 (73,044) | Year-stratified | Deleted | 2 markers (`CAP`, `ALLCAP`) | Char (496) | Fixed 3,225 |
| Pre-trained transformers | 2009–2025 (73,044) | Same year-stratified | Deleted | Original (no markers) | BPE (50,257 / ~49k) | Dynamic, max 512 |

## Optuna tuning (GRU, 2009–2021)

- Pass 1 (categorical, 20 trials, 196.6 min): trial #12, val loss 1.0594 (`batch_size=32`, `dropout=0.1`, `weight_decay=1e-4`, `lr=6e-4`).
- Pass 2 (continuous, 20 trials, 202.0 min): trial #6, val loss 1.0426 (`batch_size=32`, `dropout=0.1195`, `weight_decay=0.0364`, `lr=0.000959`).

## Training settings: tuned GRU vs pre-trained transformers

| Setting | Tuned GRU | `distilgpt2` | `SmolLM2-360M` |
|---|---|---|---|
| Params | 2.88M | 81.9M | 361.8M |
| Epochs | 30 + 5 | 3 | 1 |
| Learning rate | `9.6e-4`, then `4.8e-4` | `5e-5` | `3e-5` |
| Schedule | `ReduceLROnPlateau` | 5% warmup + cosine | 5% warmup + cosine |
| Effective batch | 32 | 32 (`8×4`) | 32 (`4×8`, grad ckpt) |
| Precision | CUDA AMP | `fp16` | `fp32` |
| Runtime (T4) | — | 27.83 min | 73.25 min |
| Peak VRAM | — | 5,070 MB | 6,724 MB |

## Model results

| Model | Data | Vocab | Val loss | Test loss | Test acc | Test PPL | Full BPC | Pre-2020 BPC | Post-2020 BPC | Full BPB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LSTM (raw) | 2009–2021 | 734 | 1.2760 | 1.2714 | 64.45% | 3.5657 | - | - | - | - |
| GRU (raw) | 2009–2021 | 734 | 1.2357 | 1.2302 | 65.73% | 3.4220 | - | - | - | - |
| Hand-written Transformer (4L, 23.35 min) | 2009–2021 clean | 358 | 1.2542 | - | - | - | - | - | - | - |
| LSTM (clean) | 2009–2021 clean | 358 | 1.1811 | 1.1650 | 65.40% | 3.2059 | - | - | - | - |
| GRU (clean) | 2009–2021 clean | 358 | 1.1182 | 1.1012 | 67.23% | 3.0079 | - | - | - | - |
| GRU (tuned) | 2009–2025 clean | 496 | - | 0.9159 | 72.68% | 2.4989 | 1.4406 | 1.5442 | 1.3596 | 1.4255 |
| `distilgpt2` (zero-shot) | 2009–2025 clean | 50,257 | - | - | - | 81.20* | 1.5999 | 1.6352 | 1.5722 | 1.5835 |
| `distilgpt2` (fine-tuned, 3 ep) | 2009–2025 clean | 50,257 | 2.9095 | - | - | 30.07* | 1.2384 | 1.3157 | 1.1779 | 1.2257 |
| `SmolLM2-360M` (zero-shot) | 2009–2025 clean | ~49k | - | - | - | 40.96* | 1.4149 | 1.4977 | 1.3501 | 1.4004 |
| `SmolLM2-360M` (fine-tuned, 1 ep) | 2009–2025 clean | ~49k | 2.7222 | - | - | 17.55* | 1.0919 | 1.1783 | 1.0241 | 1.0807 |

`*` Subword token perplexity cannot be compared directly to character-level perplexity. Compare using raw-character BPC or UTF-8 BPB. On the tuned GRU (24 `<UNK>` tokens across 7,162 test posts), marker-step BPC (`0.9159 / ln(2) = 1.3213`) understates raw-character BPC (`1.4406`) because `CAP_TOKEN` and `ALLCAP_TOKEN` expand sequence length by `1.0903×`.

Test-set denominator check (7,162 posts): `pre_2020` (3,994 posts) has exact 0-char / 0-byte difference across all three models (`430,738` chars, `433,723` bytes). `post_2020` (3,168 posts) differs by 540–594 chars (`~0.06%`) because 2 posts exceeded `max_seq_len=512`.

## Generation and authorship scores (18 matched samples per model)

Prompts: `"Today"`, `"The Democrats"`, `"FAKE NEWS"`, `"We are going to"`, `"Thank you to"`, `""` at temperatures `0.4`, `0.7`, `0.9`.

| Model | Avg words | `distinct-1` | `distinct-2` | `distinct-3` | 3-gram rep rate | Trump pred (all 18 / prompted 15) | Mean prob (all 18 / prompted 15) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Real Trump test (500) | - | - | - | - | - | 94.6% | 0.868 |
| Real other test (500) | - | - | - | - | - | 4.4% | 0.134 |
| GRU (tuned) | 37.9 | 0.521 | 0.832 | 0.923 | 0.006 | 94.4% / 93.3% | 0.908 / 0.910 |
| `distilgpt2` | 50.7 | 0.516 | 0.800 | 0.877 | 0.062 | 100.0% / 100.0% | 0.966 / 0.960 |
| `SmolLM2-360M` | 45.3 | 0.565 | 0.871 | 0.946 | 0.009 | 88.9% / 100.0% | 0.858 / 0.935 |

Note: the authorship refit used the full 56,571 rows of `fschlatt/trump-tweets` rather than the deduplicated 44,593 rows in `classification_model.ipynb` (held-out accuracy 0.9469, macro F1 0.9468, `n=22,629`).

Saved charts: `saved_models/pretrained_transformer/plots/bpc_comparison.png` and `loss_curves.png`. Raw files: `saved_models/gru_eval/`, `saved_models/pretrained_transformer/{distilgpt2,smollm2_360m}/`, and `plots/authorship_scores.json`.

## Hand-written transformer vs pre-trained transformers

- Architecture: hand-written (4L, d=128, 8H, sinusoidal PE, ReLU FFN 512, post-LN, no dropout, char vocab 358) vs `distilgpt2` (6L, d=768, 12H, learned PE, GELU, pre-LN, BPE 50,257) and `SmolLM2-360M` (RoPE, GQA, SwiGLU, RMSNorm, pre-LN, BPE ~49k).
- Benefits of pre-trained: strong English transfer from large corpora, 3–5× shorter subword sequences (lower `O(L^2)` attention cost), faster convergence (1–3 epochs vs 15), and stronger decoding tools (KV-cache, top-p, repetition penalty).
- Trade-offs: fixed architecture and tokeniser (fewer clean ablations), possible pre-2024 tweet overlap in `SmolLM2`, inherited web priors, larger cloud GPU/storage footprint, and need for BPC/BPB normalisation.

## Key findings and limitations

- `SmolLM2-360M` outperforms the tuned GRU by 0.3487 BPC (and already beats it zero-shot: 1.4149 vs 1.4406). `distilgpt2` beats the GRU by 0.2022 BPC.
- Post-2020 Truth Social posts have lower BPC than pre-2020 tweets across all models, including the scratch-trained GRU and zero-shot 2019 `distilgpt2`, showing that text predictability contributes alongside any pre-training overlap.
- Concrete failure examples:
  - GRU: non-words (`Tournand`, `Mandans`, `smeliable`), dot runs (`....`), and bare domains on all 3 unconditional samples (`hannity.com/...`, `humanessevance.com/...`).
  - `distilgpt2`: flag-emoji loops on `"We are going to"` and `"Thank you to"`, bare domains (`DonaldJTrump.com/...`, `rumble.com/...`), and hashtag repetition (pushing TF-IDF classifier confidence above real Trump tweets).
  - `SmolLM2-360M`: source code leak on all 3 unconditional samples (C++ `#include "stdafx.h"` at `T=0.4`, Python `# -*- coding: utf-8 -*-` at `T=0.7` and `T=0.9`) when seeded with `eos_token_id` after 1 epoch (the two Python samples were predicted non-Trump while the C++ sample still scored as Trump); occasional bare domains (`DonaldJTrump.com/...`, `rumble.com/...`) and hashtag loops (`#CelebApprenticeTrumpTrainWreck`).
- `SmolLM2-360M` trained for only 1 epoch in `fp32` (val loss still falling: `2.888 → 2.773 → 2.731 → 2.722`) because `fp16` autocast overflowed its `bfloat16`-pretrained weights to `NaN` on T4, and `fp32` ran faster than emulated `bf16` on T4.
- Hand-written transformer has no saved checkpoint, so only its 2009–2021 val loss (`1.2542`) is reported.
