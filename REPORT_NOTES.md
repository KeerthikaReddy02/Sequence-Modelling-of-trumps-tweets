# Report notes: sequence modelling of Donald Trump's posts

These notes summarise the key decisions, experimental differences, results, and limitations from the project. They are written as a plain reference for the final report.

## 1. Project overview and datasets

The main task is autoregressive language modelling (next-token prediction) to generate posts in Donald Trump's writing style. A side experiment in `src/dl_seq_modeling/models/classification_model.ipynb` trains a binary classifier (Trump vs other politicians) using TF-IDF unigrams/bigrams (167,406 features) and logistic regression (`C=1.0`). On a balanced dataset of 44,593 Trump tweets and 44,593 sampled political tweets (test set: 17,838), it reaches 0.94 accuracy and 0.94 macro F1. This classifier can later be used to evaluate how Trump-like generated text is.

The main generation dataset, `src/dl_seq_modeling/dataset/combined_tweets.csv`, combines:

- Twitter posts (2009–2021) from `fschlatt/trump-tweets`
- Truth Social posts (2022–2025) from `djt_posts_dec2025-selected-columns.csv`

This gives 88,666 raw rows and 73,044 non-retweets after filtering (40,310 before 2020 and 32,734 from 2020 onwards).

## 2. Nuances of data preprocessing and tokenisation across experiments

Preprocessing and tokenisation evolved across five distinct stages in the repository. It is worth documenting these differences in the report so comparisons stay honest and reproducible.

### Stage A: Raw baselines (`recurrent_baseline.ipynb`, `transformer.ipynb`)

Both notebooks loaded `fschlatt/trump-tweets` (2009–2021) directly with minimal processing. Retweets, URLs, mentions, and original capitalisation were kept. The split was a random 80/10/10 split rather than year-stratified. `recurrent_baseline.ipynb` fixed `seed=42` and built a 734-character vocabulary, whereas `transformer.ipynb` did not fix a seed and ended up with a 696-character vocabulary. Both padded sequences to 318 characters and used `0` for `<PAD>` and `1` for `<UNK>`.

### Stage B: Controlled preprocessing ablations (`data-processing-experiments.ipynb`, `Data preprocessing.docx`)

Each preprocessing idea was tested individually on a 2-layer `BaselineLSTM` (embedding 128, hidden 256, dropout 0.2) using paired permutation tests and five seeds (42, 123, 456, 789, 2026). Notably, this notebook joined tweets with newlines into one continuous character stream and placed `<UNK>` at index `0` (resulting in a 469-character vocabulary in the final combined experiment).

Techniques rejected because they hurt validation BPC, were not significant, or removed too much style:

- Unicode normalisation (not significant)
- Removing or tokenising hashtags (worse or not significant)
- Pure lowercasing (best raw BPC improvement, but discarded stylistic capitalisation)

Accepted changes and their five-seed mean validation BPC:

- Baseline (remove retweets, URLs, extra spaces): 2.0776
- Add mention removal and lowercasing with a capital marker: 1.9690
- Change to a year-stratified split within 2009–2021: 1.9105
- Add 2022–2025 Truth Social posts: 1.8302

### Stage C: Preprocessed 2009–2021 baselines (`data-preprocessing-lstm-gru-tweets.ipynb`, `data-processing-transformer-tweets.ipynb`)

These notebooks kept 46,694 non-retweets (2009–2021) and switched to a year-stratified 80/10/10 split (`seed=42`: 37,349 train, 4,669 validation, 4,676 test), sorted chronologically within each split. URLs (`http\S+|www.\S+`) and `@` mentions (`@\w+`) were deleted, and extra whitespace was collapsed.

Only one casing marker was used here: `CAP_TOKEN` (`\uE003`) was placed before words with two or more uppercase letters, and the rest of the text was lowercased. Title-case words and standalone `I` lost their capitalisation. The character vocabulary shrank to 358 (`<PAD>=0`, `<UNK>=1`), with fixed padding to 318 characters. A small inference quirk occurred here: prompting with `"Today"` produced `<UNK>oday` because raw uppercase `'T'` was never seen during training.

### Stage D: Tuned GRU on combined 2009–2025 data (`gru-tuned.ipynb`)

This run expanded to all 73,044 non-retweets (2009–2025) using the same year-stratified 80/10/10 split (`seed=42`: 58,428 train, 7,303 validation, 7,313 test). URLs and `@` mentions were still deleted with the same regexes.

Capitalisation handling was upgraded to two private-use markers: `CAP_TOKEN` (`\uE003`) for title-case words and standalone `I`, and `ALLCAP_TOKEN` (`\uE004`) for all-caps words. A `decode_generated_text()` regex restored casing during generation and fixed the `<UNK>oday` issue. Because Truth Social posts can be much longer than tweets, fixed padding jumped from 318 to 3,225 characters, and the vocabulary grew to 496 characters.

### Stage E: Pre-trained transformers (`src/dl_seq_modeling/pretrained_transformer/`)

The new pipeline uses the exact same 73,044 non-retweets and `seed=42` year-stratified split from `src/dl_seq_modeling/dataset.py`. URLs and `@` mentions are still deleted using the exact same regexes, and whitespace is still collapsed. No placeholder tokens like `<URL>` or `<USER>` were introduced, matching the earlier ablation result where deletion outperformed tokenisation.

The main changes are driven by pre-trained weights:

- Lowercasing and private-use markers (`\uE003`, `\uE004`) were removed so original capitalisation and punctuation remain intact. Pre-trained embeddings already understand words like `"FAKE"` and `"HUGE"`, whereas private-use markers create out-of-distribution tokens.
- Character-level dictionaries were replaced with each model's byte-level BPE subword tokeniser (50,257 tokens for `distilgpt2`; roughly 49k tokens for `SmolLM2`). Byte-level BPE removes `<UNK>` tokens completely and shortens sequences roughly 3 to 5 times compared to characters.
- An explicit `eos_token` is appended to each post so generation learns where a post ends.
- Because GPT-2-style tokenisers lack a separate pad token, `pad_token` is set to `eos_token`. Padding uses `-100` as the loss ignore index via `DataCollatorForLanguageModeling(mlm=False)` instead of `0`.
- Dynamic batch padding (capped at `max_seq_len=512` tokens, with `group_by_length=True` to group similarly sized posts into the same batch) replaces fixed 3,225-character padding. After URL/mention removal, 71,547 non-empty posts remain (1,497 empty posts dropped; median 100 chars, p95 438, p99 848, max 2,933). Only 22 posts (0.03%) exceed 2,000 characters (~500 tokens).
- HTML entities (such as `&amp;` / `&amp,`) and very short non-empty posts (minimum 1 character) are left untouched to preserve parity with the GRU cleaning pipeline. Earlier ablations showed HTML entity decoding had a negligible effect (mean val BPC 2.0788 vs 2.0776 baseline).
- Tokenisers are saved together with model weights via `save_pretrained()`, avoiding the separate `char_to_idx.json` dependency.
- Note that `AutoModelForCausalLM` shifts logits and labels internally during training, unlike the manual `batch[:, :-1]` and `batch[:, 1:]` slicing used in the GRU loop.

### Summary of preprocessing and tokenisation changes

| Experiment | Years & posts | Split method | URLs & mentions | Casing scheme | Tokenisation & vocab | Sequence length |
|---|---|---|---|---|---|---|
| Raw RNN / Transformer | 2009–2021 (with retweets) | Random 80/10/10 | Kept | Original | Char (734 / 696) | Fixed 318 |
| Ablation LSTM | 2009–2021 / 2025 | Sequential then yearly | Deleted | Tested variants | Char stream (469 final) | Streamed |
| Clean RNN / Transformer | 2009–2021 (46,694) | Year-stratified 80/10/10 | Deleted | 1 marker (`CAP_TOKEN`, 2+ caps) | Char (358) | Fixed 318 |
| Tuned GRU | 2009–2025 (73,044) | Year-stratified 80/10/10 | Deleted | 2 markers (`CAP`, `ALLCAP`) | Char (496) | Fixed 3,225 |
| Pre-trained Transformers | 2009–2025 (73,044) | Same year-stratified 80/10/10 | Deleted | Original (no markers) | Byte-level BPE (50,257 / ~49k) | Dynamic, max 512 |
| Authorship classifier | 44,593 Trump + 44,593 other | Random 80/20 | Dataset text | TF-IDF default | Word 1–2 grams (167,406) | Bag of n-grams |

### Forced vs deliberate choice

A useful point for the report: switching from character-level to subword tokenisation was not forced by the Transformer architecture itself. Our own hand-written Transformer in `data-processing-transformer-tweets.ipynb` uses characters. It was forced by using pre-trained weights, because each model's embedding matrix and output head (`lm_head`) are tied to exact token IDs from its original tokeniser. Feeding custom character IDs would look up unrelated vectors and discard pre-training knowledge.

By contrast, removing lowercasing and `CAP_TOKEN`/`ALLCAP_TOKEN` markers, appending `eos_token`, and keeping URL/mention deletion identical were deliberate design choices.

## 3. Hand-written transformer vs two pre-trained transformers

### Architectural and training differences

The hand-written decoder-only Transformer (`src/dl_seq_modeling/models/transformer.ipynb` and `notebooks/data-processing-transformer-tweets.ipynb`) is a compact teaching implementation: 4 layers, embedding size 128, 8 attention heads (head dimension 16), sinusoidal positional encoding computed with a Python loop (`max_len=320`), a ReLU feed-forward block (hidden 512), post-LayerNorm residual blocks, no dropout, no KV-cache, and a character vocabulary of 358 (696 raw). It trained from scratch with `AdamW(lr=3e-4)` for 15 epochs in 23.35 minutes.

The two pre-trained Transformers are production decoder-only models:

- `distilbert/distilgpt2` (~82M parameters): 6 layers, hidden size 768, 12 attention heads, learned positional embeddings, GELU, pre-LayerNorm, context length 1,024, vocabulary 50,257. Distilled from GPT-2 (2019) on OpenWebText.
- `HuggingFaceTB/SmolLM2-360M` (~360M parameters): modern Llama-style dense decoder with rotary embeddings (RoPE), grouped-query attention (GQA), SwiGLU, RMSNorm, pre-LayerNorm, KV-cache support, context length 8,192, and an English-focused ~49k vocabulary. An optional preset for `SmolLM2-1.7B` with LoRA is included for higher capacity.

### Why two pre-trained base models (and why these ones)

Raw base models were chosen instead of instruction-tuned or chat variants, because the task is social media post continuation rather than assistant dialogue. Instruction tuning introduces chat formatting and alignment behaviour that works against raw style imitation.

Both chosen models are ungated under the Apache 2.0 licence, so they download cleanly on Kaggle and in grading environments without token secrets. Gated models such as `Llama-3.2-1B` and `Gemma-3-1b-pt` were skipped to avoid access friction. `Qwen3-0.6B-Base` and `Qwen3-1.7B-Base` are strong ungated alternatives, but their ~151k vocabulary is heavily multilingual and dedicates many parameters to tokens rarely used in English posts.

Using two pre-trained models together turns a single jump (2.8M scratch GRU to modern pre-trained model) into a clearer progression across era and scale:

- `distilgpt2` (2019) acts as a fast end-to-end check and an anti-leakage control, because it cannot have seen 2020–2025 Truth Social posts during pre-training.
- `SmolLM2-360M` acts as the main modern baseline that still supports full fine-tuning comfortably on a 16 GB Kaggle T4 GPU.

### Benefits of switching from the hand-written Transformer to pre-trained models

- Language transfer: the models already know English grammar, idioms, and named entities instead of learning English solely from 73,044 posts.
- Lower attention cost relative to text length: subword sequences are 3 to 5 times shorter than characters, which sharply reduces quadratic (`L^2`) attention overhead.
- Faster fine-tuning convergence: typically 2 to 3 epochs with a low learning rate (`3e-5` to `5e-5`), linear warmup (5%), and cosine decay, rather than 15 or more epochs from scratch.
- Better coherence on longer Truth Social posts and stronger tooling (`Trainer`, automatic precision selection, KV-cache, and `model.generate()` with top-p sampling and repetition penalty).

### Limitations and trade-offs compared to the hand-written Transformer

- Loss of white-box control: architecture choices such as vocabulary, positional encoding, normalisation, and layer layout are fixed by the checkpoint, so clean architectural ablations are no longer possible.
- Pre-training data leakage: the hand-written Transformer has provably zero external exposure, whereas modern models like `SmolLM2` may have seen public pre-2024 tweets on the web.
- Inherited web priors: generated style blends web pre-training priors with fine-tuning data rather than reflecting only the target corpus.
- Larger compute and storage footprint: 82M to 360M parameters require cloud GPUs (local machine is an Apple M1 with 8 GB RAM) and checkpoint weights are too large to commit to git.
- Harder fair evaluation: subword perplexity and accuracy cannot be compared directly to character-level metrics, so everything must be normalised to BPC or BPB.

The hand-written Transformer still plays an important role in the report. It shows an end-to-end implementation of causal self-attention from scratch, and it serves as a pure from-scratch reference demonstrating that pre-training and scale—not simply using a Transformer—explain most of the improvement over the GRU.

## 4. Training differences: tuned GRU vs pre-trained Transformers

| Setting | Tuned GRU (from scratch) | Pre-trained Transformers (fine-tuning) |
|---|---|---|
| Learning rate | `9.6e-4`, then `4.8e-4` | `5e-5` (`distilgpt2`), `3e-5` (`SmolLM2-360M`) |
| Schedule | `ReduceLROnPlateau(factor=0.5, patience=2)` | Linear warmup (5%) + cosine decay |
| Epochs | 30 + 5 | 3 (`distilgpt2`), 1 (`SmolLM2-360M`, due to T4 `fp32` runtime) |
| Effective batch size | 32 | 32 (`8×4` for `distilgpt2`; `4×8` + gradient checkpointing for `SmolLM2-360M`) |
| Precision | CUDA AMP | `fp16` (`distilgpt2`), `fp32` (`SmolLM2-360M` on T4) |
| Validation cadence | Once per epoch | Every 250 steps (`distilgpt2`), every 450 steps (`SmolLM2-360M`) |
| Decoding | Manual char loop + `decode_generated_text()` | `model.generate()` (`top_p=0.9`, `T` in `{0.4, 0.7, 0.9}`, repetition penalty 1.1) |

For the GRU, Optuna Bayesian optimisation (`TPESampler(seed=42)` and `MedianPruner`, 2009–2021 split) ran in two passes:

- Pass 1 (categorical, 20 trials, 196.6 min): best trial #12, val loss 1.0594 (`batch_size=32`, `dropout=0.1`, `weight_decay=1e-4`, `lr=6e-4`).
- Pass 2 (continuous, 20 trials, 202.0 min): best trial #6, val loss 1.0426 (`batch_size=32`, `dropout=0.1195`, `weight_decay=0.0364`, `lr=0.000959`).

For the pre-trained Transformers, this round uses full fine-tuning only (`distilgpt2` and `SmolLM2-360M`). A single preset run per model is executed first rather than a learning-rate sweep, to check convergence and overfitting before spending extra GPU time.

## 5. Evaluation strategy

Raw subword perplexity and accuracy cannot be compared directly to the GRU's character-level values. Predicting one of ~50k subwords (3 to 5 characters at once) is on a completely different scale from predicting one of 496 characters.

To keep comparisons fair, `src/dl_seq_modeling/pretrained_transformer/evaluate.py` reports:

- Bits Per Character (BPC) and Bits Per Byte (BPB) over the same test posts: total negative log-likelihood in nats, divided by `ln(2)` and total raw characters (or UTF-8 bytes). The Transformer numerator includes the `eos_token` prediction loss while the GRU has no EOS token, making the comparison slightly conservative in the GRU's favour. Denominators match exactly on `pre_2020` (`430,738` chars, 0 diff) and differ by only 540–594 chars (`~0.06%`) on `full` due to 2 truncated `post_2020` posts.
- Zero-shot BPC before fine-tuning vs fine-tuned BPC after training, isolating how much comes from adaptation rather than prior knowledge.
- Temporal test slices (`pre_2020`: 2009–2019 vs `post_2020`: 2020–2025) to inspect potential memorisation of older public tweets.
- Generation diagnostics across fixed prompts (`"Today"`, `"The Democrats"`, `"FAKE NEWS"`, `"We are going to"`, `"Thank you to"`, and unconditional `""`): `distinct-1/2/3`, 3-gram repetition rate, optional TF-IDF classifier score, and manual inspection.

## 6. Results summary

| Stage | Model | Data | Vocab | Params | Time (min) | Val loss | Test loss | Test acc | Test PPL | BPC (full) | BPC (pre-2020) | BPC (post-2020) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | LSTM | 2009–2021 raw | 734 | 3.89M | 27.93 | 1.2760 | 1.2714 | 64.45% | 3.5657 | - | - | - |
| Baseline | GRU | 2009–2021 raw | 734 | 3.03M | 25.40 | 1.2357 | 1.2302 | 65.73% | 3.4220 | - | - | - |
| Clean | Hand-written Transformer (4L) | 2009–2021 clean | 358 | - | 23.35 | 1.2542 | - | - | - | - | - | - |
| Clean | LSTM | 2009–2021 clean | 358 | 3.65M | 27.05 | 1.1811 | 1.1650 | 65.40% | 3.2059 | - | - | - |
| Clean | GRU | 2009–2021 clean | 358 | 2.79M | 22.55 | 1.1182 | 1.1012 | 67.23% | 3.0079 | - | - | - |
| Tuned | GRU (full data) | 2009–2025 clean | 496 | 2.88M | - | - | 0.9159 | 72.68% | 2.4989 | 1.4406* | 1.5442* | 1.3596* |
| Control | `distilgpt2` (zero-shot) | 2009–2025 clean | 50,257 | 81.9M | 0 | - | - | - | 81.20* | 1.5999 | 1.6352 | 1.5722 |
| Control | `distilgpt2` (fine-tuned, 3 ep) | 2009–2025 clean | 50,257 | 81.9M | 27.83 | 2.9095 | - | - | 30.07* | 1.2384 | 1.3157 | 1.1779 |
| Main | `SmolLM2-360M` (zero-shot) | 2009–2025 clean | ~49k | 361.8M | 0 | - | - | - | 40.96* | 1.4149 | 1.4977 | 1.3501 |
| Main | `SmolLM2-360M` (fine-tuned, 1 ep) | 2009–2025 clean | ~49k | 361.8M | 73.25 | 2.7222 | - | - | 17.55* | 1.0919 | 1.1783 | 1.0241 |

`*` Subword token perplexity values (`tok_ppl`) are shown for reference only and cannot be compared directly to character-level GRU perplexity. With the recovered `char_to_idx.json` (496 entries, `<PAD>=0`, `<UNK>=1`, `CAP_TOKEN=257`, `ALLCAP_TOKEN=258`), `gru_best_model.pth` reproduced `gru-tuned.ipynb` exactly (`0.9159` marker loss, `72.68%` acc, `2.4989` PPL, only `24` `<UNK>` tokens across 7,162 test posts). Dividing total NLL by raw characters instead of marker-expanded tokens reveals the tuned GRU's true raw-character BPC is **1.4406** (vs marker-step BPC `1.3213` = `0.9159 / ln(2)`). Full-test UTF-8 BPB: GRU `1.4255`, `distilgpt2` `1.5835 → 1.2257`, `SmolLM2-360M` `1.4004 → 1.0807`. Only 2 test posts were truncated at `max_seq_len=512` (both in `post_2020`).

### Generation diagnostics (18 samples per model)

- `GRU (tuned)`: average 37.9 words, `distinct-1` 0.521, `distinct-2` 0.832, `distinct-3` 0.923, 3-gram repetition rate 0.006 (note: character-level model still produces non-words like `Tournand` / `smeliable`, dot runs `....`, and bare domains on all 3 unconditional samples).
- `distilgpt2`: average 50.7 words, `distinct-1` 0.516, `distinct-2` 0.800, `distinct-3` 0.877, 3-gram repetition rate 0.062.
- `SmolLM2-360M`: average 45.3 words, `distinct-1` 0.565, `distinct-2` 0.871, `distinct-3` 0.946, 3-gram repetition rate 0.009 (nearly 7 times lower repetition than `distilgpt2`).

### Authorship classifier scoring (TF-IDF + logistic regression)

Refitted using the same setup as `classification_model.ipynb` (held-out accuracy 0.9469, macro F1 0.9468 on 22,629 test posts; note that this run uses the full unfiltered `fschlatt/trump-tweets` dataset). Full scores are saved in `saved_models/pretrained_transformer/plots/authorship_scores.json`, alongside charts `bpc_comparison.png` and `loss_curves.png`.

- Real Trump test posts (500 sample): 94.6% predicted Trump, mean probability 0.868.
- Real other politicians (500 sample): 4.4% predicted Trump, mean probability 0.134.
- `GRU (tuned)` (all 18 / prompted 15): 94.4% / 93.3% predicted Trump, mean probability 0.908 / 0.910.
- `distilgpt2` (all 18 / prompted 15): 100.0% / 100.0% predicted Trump, mean probability 0.966 / 0.960.
- `SmolLM2-360M` (all 18 / prompted 15): 88.9% / 100.0% predicted Trump, mean probability 0.858 / 0.935.

Note that both pre-trained models score even higher than real Trump tweets on prompted samples. For `distilgpt2` especially, a mean probability of 0.966 likely reflects over-use of high-weight cliché terms (`MAGA`, `Trump`, `FAKE NEWS`) rather than higher realism. On `SmolLM2-360M`, the drop from 100.0% (prompted) to 88.9% (all 18) comes from the two unconditional (`prompt=""`) samples that emitted Python code after only 1 epoch.

### Key findings from the runs

- Both pre-trained models substantially outperform the tuned GRU on exact raw-character BPC: `SmolLM2-360M` beats the GRU by `+0.3487` BPC (`1.0919` vs `1.4406`), and `distilgpt2` beats it by `+0.2022` BPC (`1.2384` vs `1.4406`). Remarkably, `SmolLM2-360M` zero-shot (`1.4149`) already outperforms the tuned GRU (`1.4406`) on full test BPC.
- Post-2020 Truth Social posts have lower BPC than pre-2020 tweets across all three models—including the GRU trained from scratch (`1.3596` vs `1.5442`) and zero-shot 2019 `distilgpt2` (`1.5722` vs `1.6352`). This confirms that lower post-2020 BPC is largely driven by text style (longer, more predictable prose) rather than pre-training leakage alone.
- `SmolLM2-360M` generates noticeably more coherent text than `distilgpt2` (which frequently enters emoji or hashtag loops) and avoids the character-level non-words and dot runs seen in the GRU.
- Failure cases worth discussing in the report:
  - Unconditional generation (`prompt=""`) in `SmolLM2-360M` occasionally emits Python code, because `eos_token_id` was passed as the start token after only 1 epoch of fine-tuning, triggering its pre-training prior.
  - Bare domains without `http`/`www` (such as `hannity.com/...`, `rsbnetwork.com/...`, `DonaldJTrump.com/...`) passed through the URL regex untouched. All three unconditional GRU samples and occasional `SmolLM2-360M` outputs reproduced them.
  - Hashtag repetition still appears on short prompts like `"Thank you to"` (for example, `#CelebApprenticeTrumpTrainWreck`).

## 7. Other limitations and implementation caveats to disclose

- Precision quirk on Tesla T4: `SmolLM2-360M` ships with `bfloat16` weights. Under `transformers` v5, loading them natively caused `GradScaler` to fail under `fp16` AMP, and `fp16` autocast overflowed activations to `NaN` (including zero-shot BPC). Pure `fp32` avoided `NaN` and ran roughly 1.5 times faster than software-emulated `bfloat16` on T4 (`6,724 MB` peak VRAM reported by `torch.cuda.max_memory_allocated` during training with gradient checkpointing).
- Training duration asymmetry: `distilgpt2` trained for 3 epochs (27.83 min in `fp16`), while `SmolLM2-360M` trained for 1 epoch (73.25 min in `fp32`) to fit safely within Colab T4 session limits. `SmolLM2-360M`'s validation loss was still decreasing (`2.888 → 2.773 → 2.731 → 2.722`), so additional epochs on an L4/A100 GPU with native `bf16` would likely improve it further.

- Recovered GRU vocabulary file: `char_to_idx.json` (496 entries) was merged from `main` (`7900ebe`), enabling exact parity verification and true raw-character BPC evaluation for `saved_models/gru_best_model.pth`. Detailed results are saved under `saved_models/gru_eval/`.
- Fixed padding in GRU: padding every post to 3,225 characters wastes compute on shorter tweets compared to dynamic batch padding.
- Truncation at 512 tokens: very long Truth Social posts exceeding 512 subword tokens are truncated during evaluation; report the `truncated_posts` count recorded in `metrics.json`.
- Hardware and tooling: training runs on cloud GPUs (Kaggle T4/P100), as the local Apple M1 has 8 GB RAM and no local virtual environment.
- Transformers v5 API change: `pyproject.toml` specifies `transformers>=5.24.1`, where `warmup_ratio` was removed in favour of a float `warmup_steps` argument; `train.py` checks the signature so it works on both v4 and v5.
- Repository housekeeping: large Transformer weight files are excluded via `.gitignore` (only `metrics.json`, `samples.jsonl`, and `config.json` are tracked). Root-level `config.py`, `train.py`, `predict.py`, and `notebooks/exploration.ipynb` remain empty placeholders from the initial template.
