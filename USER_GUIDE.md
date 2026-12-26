# User guide

This guide shows how to find your way around the repository, inspect the saved results, and re-run the experiments. For design reasoning see `LLM_FINETUNING_EXPLANATION.md`, and for exact tables and numbers see `REPORT_NOTES.md`.

## 1. Where things live

- `src/dl_seq_modeling/dataset/combined_tweets.csv` — merged Twitter (2009–2021) and Truth Social (2022–2025) dataset used by the final models. The merging and preprocessing ablation notebooks sit in the same folder.
- `src/dl_seq_modeling/dataset.py` — shared loader and year-stratified 80/10/10 split (`seed=42`). All final models use this split.
- `src/dl_seq_modeling/models/` — PyTorch definitions for the GRU (`gru.py`), LSTM (`lstm.py`), and pre-trained causal transformer wrapper (`pretrained_transformer.py`), plus the hand-written transformer notebook (`transformer.ipynb`) and TF-IDF authorship classifier (`classification_model.ipynb`).
- `notebooks/` — RNN, hand-written transformer, Optuna tuning, and `smollm2-pretrained-transformer.ipynb` notebooks.
- `char_to_idx.json` and `saved_models/gru_best_model.pth` — character vocabulary (496 entries) and trained weights for the tuned GRU.
- `saved_models/gru_eval/` — exact GRU evaluation metrics and 18 benchmark samples.
- `saved_models/pretrained_transformer/` — metrics, generated samples, authorship scores, and PNG charts for `SmolLM2-360M`. Full transformer weight files are ignored in git.

## 2. Checking results without retraining

If you only want to review the final results, you do not need a GPU or to install heavy packages:

- Open `saved_models/pretrained_transformer/plots/bpc_comparison.png` and `loss_curves.png` for the main charts.
- Read `saved_models/gru_eval/metrics.json` and `saved_models/pretrained_transformer/smollm2_360m/metrics.json` for exact loss, BPC, BPB, token stats, and runtime.
- Read `samples.jsonl` in each of those two folders to inspect generated text side by side.
- Read `saved_models/pretrained_transformer/plots/authorship_scores.json` for the TF-IDF classifier scores.

## 3. Environment setup

The project targets Python 3.13 or newer. On a Linux machine with CUDA:

```shell
uv sync
```

Note that `pyproject.toml` points PyTorch to the `pytorch-cu132` wheel index. On macOS or CPU-only machines, `uv sync` will not install CUDA wheels cleanly. In practice, training should run on a cloud GPU such as Google Colab or Kaggle (a T4 16 GB GPU is enough), where `torch`, `transformers`, `datasets`, `accelerate`, `pandas`, and `scikit-learn` are usually pre-installed.

## 4. Running the SmolLM2-360M notebook

Open and run `notebooks/smollm2-pretrained-transformer.ipynb` on a CUDA GPU (for example, Google Colab or Kaggle T4). It follows the same linear structure as `data-processing-transformer-tweets.ipynb` and `gru-tuned.ipynb`: data loading, year-stratified split, cleaning, tokenisation, model loading via `PretrainedTransformerLanguageModel` in `src/dl_seq_modeling/models/pretrained_transformer.py`, zero-shot and fine-tuned BPC/BPB evaluation, sample generation, and comparison against the tuned GRU.

Outputs are written to `saved_models/pretrained_transformer/smollm2_360m/`, including `best_model/` (weights and tokeniser saved together), `checkpoints/`, `metrics.json`, and `samples.jsonl`.

## 5. Working with the tuned GRU

`saved_models/gru_best_model.pth` only contains the PyTorch `state_dict`, so always load it together with `char_to_idx.json` (496 entries) using `GRULanguageModel(vocab_size=496, embed_size=128, hidden_size=512, num_layers=2)` from `src/dl_seq_modeling/models/gru.py`.

When passing prompts to the GRU, apply `add_cap_markers()` first and decode outputs with `decode_generated_text()` (both defined in `notebooks/gru-tuned.ipynb`). Passing raw uppercase ASCII letters directly turns them into `<UNK>`.

## 6. Things to watch out for

- Older baseline and tuning notebooks were run on Kaggle and contain hardcoded paths such as `/kaggle/input/...` or `/kaggle/working/...`. Update those paths if you re-run them elsewhere.
- Do not switch `SmolLM2-360M` to `fp16` on a T4 GPU. It was pre-trained in `bfloat16` and overflows to `NaN` under `fp16` autocast; the preset uses `fp32` for stability and speed on T4. On an L4 or A100 GPU, you can switch to `bf16` (the automatic detector does this when `precision="auto"`).
- The notebook handles both `transformers` v4 and v5 argument names (`warmup_ratio` vs float `warmup_steps`, `group_by_length` vs `train_sampling_strategy`, and `dtype` vs `torch_dtype`).
- If you run long jobs via Google Colab CLI, launch the training script detached and keep a short heartbeat active so idle timeouts do not drop the VM mid-run.
- When you change cleaning rules, remember that bare domains without `http` or `www` (such as `hannity.com/...`) are not caught by the current URL regex.
