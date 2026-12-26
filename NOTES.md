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
