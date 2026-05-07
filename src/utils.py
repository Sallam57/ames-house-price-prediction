"""Utility helpers for loading data and keeping the project beginner-friendly."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import RAW_DATA_DIR, TEST_PATH, TRAIN_PATH


def dataset_missing_message(missing_paths: list[Path]) -> str:
    """Return a clear message when the Kaggle files are not available locally."""
    missing_names = ", ".join(str(path) for path in missing_paths)
    return (
        "Dataset files are missing: "
        f"{missing_names}\n\n"
        "Download the Ames Housing Dataset from Kaggle, then place the files here:\n"
        f"- {TRAIN_PATH}\n"
        f"- {TEST_PATH}\n\n"
        "Kaggle competition page: https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data"
    )


def validate_dataset_files() -> None:
    """Stop early with a helpful error if the required CSV files are missing."""
    missing_paths = [path for path in [TRAIN_PATH, TEST_PATH] if not path.exists()]
    if missing_paths:
        raise FileNotFoundError(dataset_missing_message(missing_paths))


def load_raw_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load train.csv and test.csv from data/raw.

    The project intentionally does not create fake data. Real model quality only
    makes sense when the official Kaggle files are used.
    """
    validate_dataset_files()
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    return train_df, test_df


def save_dataframe(df: pd.DataFrame, path: Path) -> None:
    """Save a DataFrame after ensuring the destination folder exists."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def get_raw_data_folder() -> Path:
    """Small helper used by notebooks and README examples."""
    return RAW_DATA_DIR

