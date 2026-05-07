# %% [markdown]
# # House Price Prediction using the Ames Housing Dataset
#
# This notebook-style script walks through a complete regression machine learning
# workflow. It uses VS Code/Jupyter cell markers, so you can run each section
# step by step in VS Code, Jupyter, or Google Colab after uploading the project.
#
# Before running, place the Kaggle files here:
#
# - `data/raw/train.csv`
# - `data/raw/test.csv`

# %%
from pathlib import Path
import sys

import pandas as pd

try:
    from IPython.display import display
except ImportError:
    def display(value):
        print(value)

# Make sure Python can import the src package whether this file is run from the
# project root or directly from the notebooks folder.
PROJECT_ROOT = Path.cwd()
if PROJECT_ROOT.name == "notebooks":
    PROJECT_ROOT = PROJECT_ROOT.parent

sys.path.append(str(PROJECT_ROOT))

from src.config import FIGURES_DIR, MODEL_PATH, SUBMISSION_PATH, ensure_project_directories
from src.eda import run_eda, print_data_understanding
from src.features import add_engineered_features
from src.modeling import run_training_workflow
from src.predict import generate_submission
from src.preprocessing import identify_feature_types, remove_extreme_outliers
from src.utils import load_raw_data

ensure_project_directories()

# %% [markdown]
# ## 1. Load the Dataset
#
# We load `train.csv` and `test.csv` using pandas. If the files are missing, the
# project prints a clear message instead of creating fake data.

# %%
DATA_READY = True

try:
    train_df, test_df = load_raw_data()
    print("Train shape:", train_df.shape)
    print("Test shape:", test_df.shape)
except FileNotFoundError as error:
    DATA_READY = False
    train_df = pd.DataFrame()
    test_df = pd.DataFrame()
    print(error)

# %% [markdown]
# ## 2. Data Understanding
#
# We inspect shape, column names, numerical features, categorical features,
# missing values, and the target variable `SalePrice`.

# %%
if DATA_READY:
    print_data_understanding(train_df)

# %% [markdown]
# ## 3. Exploratory Data Analysis
#
# The EDA module creates charts for missing values, target distribution,
# correlations, feature relationships, and outlier detection.

# %%
if DATA_READY:
    run_eda(train_df)
    print(f"EDA figures saved to: {FIGURES_DIR}")

# %% [markdown]
# ## 4. Feature Engineering Preview
#
# These features combine raw columns into more meaningful signals.

# %%
if DATA_READY:
    engineered_df = add_engineered_features(train_df)
    new_features = [
        "TotalSF",
        "TotalBathrooms",
        "HouseAge",
        "YearsSinceRemodel",
        "GarageAge",
        "HasGarage",
        "HasBasement",
        "HasPool",
        "HasFireplace",
        "TotalPorchSF",
    ]
    display_columns = [column for column in new_features if column in engineered_df.columns]
    print(engineered_df[display_columns].head())

# %% [markdown]
# ## 5. Preprocessing Preview
#
# We remove a small number of known extreme outliers from the training data,
# then identify numerical and categorical features after feature engineering.

# %%
if DATA_READY:
    cleaned_train_df = remove_extreme_outliers(train_df)
    print("Original rows:", len(train_df))
    print("Rows after outlier removal:", len(cleaned_train_df))

    X_preview = cleaned_train_df.drop(columns=["SalePrice"])
    engineered_preview = add_engineered_features(X_preview)
    numerical_features, categorical_features = identify_feature_types(engineered_preview)

    print("Numerical feature count:", len(numerical_features))
    print("Categorical feature count:", len(categorical_features))

# %% [markdown]
# ## 6. Model Training, Evaluation, and Tuning
#
# The workflow trains Linear Regression, Random Forest, Gradient Boosting, and
# XGBoost, evaluates them with RMSE, MAE, and R2, tunes an advanced model, then
# saves the best final pipeline.

# %%
if DATA_READY:
    final_model, results_df, importance_df = run_training_workflow(train_df, tune=True)
    print(results_df)
    print(f"Saved model to: {MODEL_PATH}")

# %% [markdown]
# ## 7. Feature Importance
#
# Feature importance helps explain which variables had the strongest influence
# on predicted house prices.

# %%
if DATA_READY and not importance_df.empty:
    print(importance_df.head(20))

# %% [markdown]
# ## 8. Final Prediction and Submission
#
# The final saved model predicts `SalePrice` for the Kaggle test set and creates
# `submission.csv` with the required columns: `Id` and `SalePrice`.

# %%
if DATA_READY:
    submission_df = generate_submission(final_model, test_df)
    print(submission_df.head())
    print(f"Saved submission to: {SUBMISSION_PATH}")
