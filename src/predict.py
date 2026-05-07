"""Generate Kaggle-ready predictions for the Ames test.csv file."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from src.config import ID_COLUMN, MODEL_PATH, SUBMISSION_PATH, TARGET_COLUMN, TEST_PATH
from src.utils import save_dataframe


def generate_submission(
    model,
    test_df: pd.DataFrame,
    output_path=SUBMISSION_PATH,
) -> pd.DataFrame:
    """Predict SalePrice for test.csv and save a Kaggle submission file."""
    if ID_COLUMN not in test_df.columns:
        raise ValueError(f"Expected an '{ID_COLUMN}' column in test.csv.")

    predictions = model.predict(test_df)
    predictions = np.clip(predictions, a_min=0, a_max=None)

    submission_df = pd.DataFrame(
        {
            ID_COLUMN: test_df[ID_COLUMN],
            TARGET_COLUMN: predictions,
        }
    )
    save_dataframe(submission_df, output_path)
    return submission_df


def main() -> None:
    """Load the saved model and create submission.csv."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run `python run_project.py` first."
        )

    if not TEST_PATH.exists():
        raise FileNotFoundError(
            f"Test file not found at {TEST_PATH}. Place Kaggle test.csv in data/raw."
        )

    model = joblib.load(MODEL_PATH)
    test_df = pd.read_csv(TEST_PATH)
    submission_df = generate_submission(model, test_df)
    print(f"Saved submission with {len(submission_df)} rows to {SUBMISSION_PATH}")


if __name__ == "__main__":
    main()

