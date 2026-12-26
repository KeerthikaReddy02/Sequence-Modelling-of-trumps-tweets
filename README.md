# Deep Learning Sequence Modelling

Sequence modelling of Donald Trump's public social media posts (2009–2025): character-level LSTM, GRU, and hand-written transformer baselines compared against full fine-tuning of two pre-trained causal transformers (`distilbert/distilgpt2` and `HuggingFaceTB/SmolLM2-360M`).

## Requirements

- [uv](https://docs.astral.sh/uv/)
- Python 3.13 or newer
- A CUDA GPU (for example, Colab or Kaggle T4) for training

## Setup

```shell
uv sync
```

## Run pre-trained transformer scripts

```shell
PYTHONPATH=src python -m dl_seq_modeling.pretrained_transformer.train --preset distilgpt2
PYTHONPATH=src python -m dl_seq_modeling.pretrained_transformer.train --preset smollm2_360m

PYTHONPATH=src python -m dl_seq_modeling.pretrained_transformer.generate \
  --model-dir saved_models/pretrained_transformer/distilgpt2/best_model \
  --output-jsonl saved_models/pretrained_transformer/distilgpt2/samples.jsonl
```

## Project structure

- `char_to_idx.json` — character vocabulary (496 entries) matching `saved_models/gru_best_model.pth`
- `src/dl_seq_modeling/`
  - `dataset.py` — shared loader and year-stratified 80/10/10 split (`seed=42`)
  - `dataset/` — raw and combined CSV datasets, merging and ablation notebooks
  - `models/` — `gru.py`, `lstm.py`, hand-written `transformer.ipynb`, and `classification_model.ipynb`
  - `pretrained_transformer/` — `config.py`, `preprocess.py`, `train.py`, `evaluate.py`, `generate.py`
- `notebooks/`
  - Baseline, preprocessing, and Optuna tuning notebooks for the LSTM, GRU, and hand-written transformer
  - `pretrained_transformer/` — runner and comparison notebooks (`01` to `04`)
- `saved_models/`
  - `gru_best_model.pth` — trained weights for the tuned GRU
  - `gru_eval/` — exact GRU test metrics and benchmark samples
  - `pretrained_transformer/` — saved metrics, samples, authorship scores, and plots (large model weights are gitignored)

## Documentation

- `USER_GUIDE.md` — how to navigate the repo, inspect saved results, and re-run the pipeline
- `REPORT_NOTES.md` — concise summary tables and key figures for the report
- `LLM_FINETUNING_EXPLANATION.md` — step-by-step walkthrough of the full pipeline, design choices, and limitations
