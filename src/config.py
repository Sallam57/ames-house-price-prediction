"""Central configuration for paths and reusable project constants."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

TRAIN_PATH = RAW_DATA_DIR / "train.csv"
TEST_PATH = RAW_DATA_DIR / "test.csv"

TARGET_COLUMN = "SalePrice"
ID_COLUMN = "Id"

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20

MODEL_PATH = MODELS_DIR / "best_house_price_model.joblib"
MODEL_METADATA_PATH = OUTPUTS_DIR / "model_metadata.json"
MODEL_RESULTS_PATH = OUTPUTS_DIR / "model_comparison.csv"
FEATURE_IMPORTANCE_PATH = OUTPUTS_DIR / "feature_importance.csv"
SUBMISSION_PATH = PROJECT_ROOT / "submission.csv"


def ensure_project_directories() -> None:
    """Create output directories before writing files."""
    for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, OUTPUTS_DIR, FIGURES_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

