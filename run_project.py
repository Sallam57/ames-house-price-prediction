"""Run the full Ames Housing machine learning workflow from the command line."""

from __future__ import annotations

import argparse
import sys

from src.config import MODEL_PATH, SUBMISSION_PATH, ensure_project_directories
from src.eda import run_eda
from src.modeling import run_training_workflow
from src.predict import generate_submission
from src.utils import load_raw_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an Ames house price prediction model.")
    parser.add_argument(
        "--skip-eda",
        action="store_true",
        help="Skip EDA chart generation if you only want to train the model.",
    )
    parser.add_argument(
        "--no-tune",
        action="store_true",
        help="Skip hyperparameter tuning for a faster first run.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_project_directories()

    try:
        train_df, test_df = load_raw_data()
    except FileNotFoundError as error:
        print(error)
        return 1

    if not args.skip_eda:
        print("Running exploratory data analysis...")
        run_eda(train_df)

    print("Training and comparing models...")
    final_model, results_df, importance_df = run_training_workflow(
        train_df=train_df,
        tune=not args.no_tune,
    )

    print("\nModel comparison:")
    print(results_df)

    if not importance_df.empty:
        print("\nTop feature importance:")
        print(importance_df.head(10))

    submission_df = generate_submission(final_model, test_df)
    print(f"\nSaved trained model to: {MODEL_PATH}")
    print(f"Saved Kaggle submission to: {SUBMISSION_PATH}")
    print(f"Submission rows: {len(submission_df)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

