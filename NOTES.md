# pre-processing deviations across hand-written models and pre-trained transformer

### Preprocessing parity with `gru-tuned.ipynb`

Most steps already match exactly: the same `combined_tweets.csv` data (2009–2025, 73,044 non-retweets), the same year-stratified 80/10/10 split (`seed=42`), and the same cleaning order and rules (URLs, `@` mentions, whitespace, dropping the same 1,497 empty posts). Bare domain links and HTML entities (`&amp;`) were left untouched in both pipelines so neither model gets cleaner text.

The older 2009–2021 notebooks had a small bug where capital markers were added before removing `@` mentions, leaving tokens like `@\uE003 gop` behind (1,642 posts in 2009–2021). Both `gru-tuned.ipynb` and the SmolLM2 pipeline avoid this by removing mentions first. The overlap check in [dataset.py](file:///Users/shivoom/masters/deeplearning/Sequence-Modelling-of-trumps-tweets/src/dl_seq_modeling/dataset.py) is also stricter (pairwise rather than three-way), with no change to the split itself.

### Only differences kept for SmolLM2-360M

These are kept because the pre-trained model requires them:

- Casing is kept as written rather than lowercased with `\uE003` / `\uE004` markers, since SmolLM2's tokeniser already handles capitals natively and private-use characters would corrupt its embeddings.
- Text uses SmolLM2's pre-trained BPE vocabulary (~49k tokens) instead of `char_to_idx`, because the model weights depend on those exact token IDs.
- Each post ends with an `eos_token` so generation knows when to stop.
- Batches are padded dynamically up to 512 tokens (truncating only 2 of 7,162 test posts) rather than fixed-padded to 3,225 characters, avoiding wasted attention compute.

All code cells in the new notebook parse cleanly, and there are no leftover references to the removed folder. The prose in `smollm2-finetuned.ipynb` already uses British English (`tokenisation`, `tokeniser`, `capitalisation`), with only Python import names remaining unchanged.

# Capping Max Sequence Length for SLM


`eos_token` and `MAX_SEQ_LEN = 512` solve two completely different problems:

- **`eos_token`** is a **semantic boundary** — it tells the model *"this post is over"* so it learns typical post endings and knows when to stop during generation.
- **`MAX_SEQ_LEN = 512`** is a **memory and compute safety cap** during training and evaluation.

Specifically, in [smollm2-pretrained-transformer.ipynb](file:///Users/shivoom/masters/deeplearning/Sequence-Modelling-of-trumps-tweets/notebooks/smollm2-pretrained-transformer.ipynb#L261-L304):

1. **Protects GPU memory & speed (`O(L²)` attention):** Transformer self-attention scales quadratically with sequence length `L`. Without a hard cap, a handful of very long outlier Truth Social posts (the longest in training is **664 tokens**, per [metrics.json](file:///Users/shivoom/masters/deeplearning/Sequence-Modelling-of-trumps-tweets/saved_models/pretrained_transformer/metrics.json)) could spike VRAM and slow down or OOM a batch on a T4 GPU.
2. **It's a ceiling, not a fixed size:** Because `build_hf_dataset` uses `padding=False` along with dynamic batch padding and `group_by_length=True`, short tweets are **not** padded out to 512. Looking at `train_token_stats` in [metrics.json](file:///Users/shivoom/masters/deeplearning/Sequence-Modelling-of-trumps-tweets/saved_models/pretrained_transformer/metrics.json):
   - Median: **26 tokens**
   - Mean: **36 tokens**
   - 95th percentile: **106 tokens**
   - 99th percentile: **202 tokens**
   - Max: **664 tokens**
3. **Almost nothing gets truncated:** Capping at 512 is a clean sweet spot — per [LLM_FINETUNING_EXPLANATION.md](file:///Users/shivoom/masters/deeplearning/Sequence-Modelling-of-trumps-tweets/LLM_FINETUNING_EXPLANATION.md#L79), only **2 out of 7,162** test posts exceed 512 tokens (both in `post_2020`, affecting just **0.06%** of test characters).

*(Similarly, during generation, `MAX_NEW_TOKENS = 120` is a separate safety cap in case the model happens not to emit `eos_token`.)*

Ran count cleaned posts over 512 characters · Exited with code 1
Ran count cleaned posts over length thresholds

Two things here — first a unit catch, then the drop-vs-truncate trade-off:

### 1. `512` is **tokens**, not characters
In SmolLM2's byte-level BPE tokenizer, one subword token averages roughly 3–5 characters, so **`MAX_SEQ_LEN = 512` tokens** fits posts up to roughly **2,000+ characters**.

Across the 71,547 cleaned non-retweet posts in [combined_tweets.csv](file:///Users/shivoom/masters/deeplearning/Sequence-Modelling-of-trumps-tweets/src/dl_seq_modeling/dataset/combined_tweets.csv):
- **> 512 characters:** **2,165 posts (3.03%)** — removing these would needlessly throw away over two thousand real posts that actually *fit* inside SmolLM2's 512-token window.
- **> 2,048 characters:** only **19 posts (0.03%)** (max: 2,933 characters).
- **> 512 tokens:** on the test set, only **2 of 7,162 posts** exceed the limit.

### 2. Even for posts **> 512 tokens**, truncating is better than dropping
1. **Fair comparison with the GRU:** The tuned GRU is evaluated on the exact same `train` / `val` / `test` split (7,162 test posts). Dropping rows from SmolLM2 breaks 1:1 dataset parity between the two models.
2. **Avoids bias against long posts:** Those rare > 512-token posts are real, longer Truth Social posts in `post_2020`. Dropping them selectively removes the hardest/longest examples from evaluation instead of handling them like a real model has to.
3. **Preserves training signal:** Truncating a 664-token post to 512 tokens still gives the model 512 valid tokens to learn from instead of discarding the entire post. (And in evaluation, [compute_bpc_bpb](file:///Users/shivoom/masters/deeplearning/Sequence-Modelling-of-trumps-tweets/notebooks/smollm2-pretrained-transformer.ipynb) counts characters only from the non-truncated decoded span so the BPC numerator and denominator stay aligned.)

The only minor downside of truncating is that those tiny handful of > 512-token posts lose their trailing `eos_token` — negligible at ~0.03% of the dataset, though if you really wanted to preserve `eos` on them you could replace the last token with `eos_token_id` (or simply bump `MAX_SEQ_LEN` to `1024` on a bigger GPU, since the longest training post is 664 tokens).