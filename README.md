# Deep Learning Sequence Modelling

Sequence modelling of Donald Trump's public social media posts (2009–2025): character-level LSTM, GRU, and hand-written transformer baselines compared against full fine-tuning of a pre-trained causal transformer (`HuggingFaceTB/SmolLM2-360M`).

## Requirements

- [uv](https://docs.astral.sh/uv/)
- Python 3.13 or newer
- A CUDA GPU (for example, Colab or Kaggle T4) for training

## Setup

```shell
uv sync
```

## Run SmolLM2-360M fine-tuning

Open and run `notebooks/smollm2-pretrained-transformer.ipynb` on a CUDA GPU (for example, Colab or Kaggle T4). The model wrapper lives in `src/dl_seq_modeling/models/pretrained_transformer.py` alongside `gru.py` and `lstm.py`.

## Project structure

- `char_to_idx.json` — character vocabulary (496 entries) matching `saved_models/gru_best_model.pth`
- `src/dl_seq_modeling/`
  - `dataset.py` — shared loader and year-stratified 80/10/10 split (`seed=42`)
  - `dataset/` — raw and combined CSV datasets, merging and ablation notebooks
  - `models/` — `gru.py`, `lstm.py`, `pretrained_transformer.py`, hand-written `transformer.ipynb`, and `classification_model.ipynb`
- `notebooks/`
  - Baseline, preprocessing, and Optuna tuning notebooks for the LSTM, GRU, and hand-written transformer
  - `smollm2-pretrained-transformer.ipynb` — data cleaning, fine-tuning, generation, and GRU comparison for `SmolLM2-360M`
- `saved_models/`
  - `gru_best_model.pth` — trained weights for the tuned GRU
  - `gru_eval/` — exact GRU test metrics and benchmark samples
  - `pretrained_transformer/` — saved metrics, samples, authorship scores, and plots (large model weights are gitignored)

## Documentation

- `USER_GUIDE.md` — how to navigate the repo, inspect saved results, and re-run the pipeline
- `REPORT_NOTES.md` — concise summary tables and key figures for the report
- `LLM_FINETUNING_EXPLANATION.md` — step-by-step walkthrough of the full pipeline, design choices, and limitations
