# Deep Learning Sequence Modelling

## Introduction

This project explores how well different language models can learn and reproduce the writing style of Donald Trump from his public social media posts published between 2009 and 2025. It compares character-level LSTM and GRU models, a transformer implemented in PyTorch, and a fine-tuned SmolLM2-360M model.

The project covers data preparation, model training and tuning, text generation, and evaluation. The evaluation looks at prediction performance as well as the style, variety, repetition, and similarity to training data of the generated text. A separate classification model is also used to study how well tweet text can be distinguished from posts by other political figures.

## Project structure

- `dataset-processing-exploration/` — source and combined tweet data, along with notebooks and notes for data exploration, preparation, and merging.
  - `combined_tweets.csv` — combined tweet dataset used in the project.
  - `djt_posts_dec2025-selected-columns.csv` — a selected-column export of the December 2025 posts.
  - `combining-data.ipynb` — notebook for combining datasets.
  - `data-preprocessing-2009-2025.ipynb` and `data-processing-experiments.ipynb` — data-cleaning and preprocessing work.
  - `Data preprocessing.docx` — written notes on the preprocessing work.
- `evaluation_outputs/` — exported evaluation data, metrics, and generated samples. The files cover prediction baselines and results by time period, recurrent-model comparisons, writing style, generation diversity, qualitative comparisons, and similarity or exact-match checks.
- `notebooks/` — notebooks for preprocessing, training, tuning, generation, and evaluation.
  - `data-preprocessing-lstm-gru-tweets.ipynb` and `data-processing-transformer-tweets.ipynb` — prepare data for the recurrent and transformer models.
  - `recurrent_baseline.ipynb` — trains baseline recurrent models.
  - `gru-tuning-bayesian-optimisation.ipynb` and `gru-tuned-final.ipynb` — tune the GRU and run the selected configuration.
  - `smollm2-pretrained-transformer.ipynb` — fine-tunes SmolLM2 and generates text.
  - `evaluation.ipynb` — compares model predictions and generated text.
- `results/` — model outputs from training and generation, including metrics, sample text, and plots.
  - `gru/`, `lstm/`, and `transformer/` — results for the baseline models.
  - `gru-bayesian-tuning/` — tuning history and plots from Bayesian optimisation.
  - `gru-tuned-best/` — results and generated samples from the selected tuned GRU.
  - `pretrained-transformer/` — metrics and plots from the fine-tuned SmolLM2 model.
- `saved_models/` — saved model checkpoints and supporting files.
  - `classification/` — the trained classifier and its TF-IDF vectorizer.
  - `gru-tuned-best/` — the selected GRU checkpoint and its character vocabulary.
  - `gru_eval/` — prepared evaluation data and generated GRU samples.
  - `recurrent_baseline/` — baseline recurrent-model metrics.
- `src/dl_seq_modeling/models/` — PyTorch model implementations.
  - `lstm.py` and `gru.py` — recurrent language models.
  - `transformer.py` — the project’s transformer language model.
  - `pretrained_transformer.py` — wrapper for a pre-trained causal language model.
  - `classification_model.py` — tweet-cleaning and TF-IDF logistic-regression classification workflow.
