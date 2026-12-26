"""Shared dataset loading and year-stratified splits matching gru-tuned.ipynb."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

DEFAULT_SEED = 42
START_YEAR = 2009
END_YEAR = 2025

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COMBINED_CSV = PROJECT_ROOT / "src" / "dl_seq_modeling" / "dataset" / "combined_tweets.csv"


def load_raw_posts(
    csv_path: str | Path = DEFAULT_COMBINED_CSV,
    start_year: int = START_YEAR,
    end_year: int = END_YEAR,
) -> pd.DataFrame:
    """Load combined 2009-2025 posts and filter to non-retweets."""
    df = pd.read_csv(csv_path).copy()
    df["tweet_id"] = df.index

    is_rt = (
        df["is_retweet"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"true": True, "false": False})
    )
    df = df[is_rt == False].copy()  # noqa: E712

    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce", utc=True)
    df["text"] = df["text"].astype("string").fillna("")
    df = df.dropna(subset=["datetime"]).copy()
    df["year"] = df["datetime"].dt.year
    return df[df["year"].between(start_year, end_year)].copy()


def make_year_stratified_splits(
    df: pd.DataFrame,
    seed: int = DEFAULT_SEED,
    start_year: int = START_YEAR,
    end_year: int = END_YEAR,
    test_val_size: float = 0.20,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split posts 80/10/10 within each year, sorted chronologically per split."""
    train_parts, val_parts, test_parts = [], [], []

    for year in range(start_year, end_year + 1):
        year_df = df[df["year"] == year].copy()
        if len(year_df) < 2:
            continue
        year_train, year_holdout = train_test_split(
            year_df, random_state=seed, test_size=test_val_size, shuffle=True
        )
        year_val, year_test = train_test_split(
            year_holdout, random_state=seed, test_size=0.50, shuffle=False
        )
        train_parts.append(year_train)
        val_parts.append(year_val)
        test_parts.append(year_test)

    train_df = pd.concat(train_parts, ignore_index=True).sort_values("datetime").reset_index(drop=True)
    val_df = pd.concat(val_parts, ignore_index=True).sort_values("datetime").reset_index(drop=True)
    test_df = pd.concat(test_parts, ignore_index=True).sort_values("datetime").reset_index(drop=True)

    train_ids, val_ids, test_ids = set(train_df["tweet_id"]), set(val_df["tweet_id"]), set(test_df["tweet_id"])
    assert len(train_ids & val_ids) == 0
    assert len(train_ids & test_ids) == 0
    assert len(val_ids & test_ids) == 0
    assert len(train_df) + len(val_df) + len(test_df) == len(df)
    return train_df, val_df, test_df


def load_splits(
    csv_path: str | Path = DEFAULT_COMBINED_CSV,
    seed: int = DEFAULT_SEED,
    start_year: int = START_YEAR,
    end_year: int = END_YEAR,
) -> Dict[str, pd.DataFrame]:
    """Return {'train', 'val', 'test'} DataFrames."""
    df = load_raw_posts(csv_path=csv_path, start_year=start_year, end_year=end_year)
    train_df, val_df, test_df = make_year_stratified_splits(
        df, seed=seed, start_year=start_year, end_year=end_year
    )
    return {"train": train_df, "val": val_df, "test": test_df}


def get_temporal_slices(df: pd.DataFrame, cutoff_year: int = 2020) -> Dict[str, pd.DataFrame]:
    """Split an evaluation DataFrame into full, pre-cutoff, and post-cutoff slices."""
    return {
        "full": df,
        f"pre_{cutoff_year}": df[df["year"] < cutoff_year].reset_index(drop=True),
        f"post_{cutoff_year}": df[df["year"] >= cutoff_year].reset_index(drop=True),
    }
