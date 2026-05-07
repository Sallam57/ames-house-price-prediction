"""Preprocessing logic for numerical and categorical Ames features."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import ID_COLUMN, TARGET_COLUMN


def remove_extreme_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Remove the most famous extreme Ames outliers.

    Two homes have extremely large living area but surprisingly low sale prices.
    They can pull regression models in the wrong direction, so we remove only
    this clearly documented pattern instead of deleting many rows aggressively.
    """
    cleaned_df = df.copy()

    if {"GrLivArea", TARGET_COLUMN}.issubset(cleaned_df.columns):
        outlier_mask = (cleaned_df["GrLivArea"] > 4000) & (cleaned_df[TARGET_COLUMN] < 300000)
        cleaned_df = cleaned_df.loc[~outlier_mask].copy()

    return cleaned_df


def identify_feature_types(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Identify numerical and categorical predictors after feature engineering."""
    feature_df = df.drop(columns=[TARGET_COLUMN], errors="ignore").copy()
    feature_columns = [column for column in feature_df.columns if column != ID_COLUMN]

    numerical_features = (
        feature_df[feature_columns]
        .select_dtypes(include=[np.number])
        .columns
        .tolist()
    )
    categorical_features = [column for column in feature_columns if column not in numerical_features]

    return numerical_features, categorical_features


def _build_one_hot_encoder() -> OneHotEncoder:
    """Create a OneHotEncoder that works across common scikit-learn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(
    numerical_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    """Build a ColumnTransformer for missing values, scaling, and encoding."""
    numerical_pipeline = Pipeline(
        steps=[
            # Median is robust for skewed housing variables like LotArea.
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            # Missing categorical values often mean "None" in Ames, but the most
            # frequent category is a safe beginner-friendly default.
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", _build_one_hot_encoder()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

