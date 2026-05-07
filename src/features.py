"""Feature engineering utilities for the Ames Housing Dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def _numeric_series(df: pd.DataFrame, column: str, fill_value: float | None = 0.0) -> pd.Series:
    """Return a numeric column or a default series when the column is unavailable."""
    if column not in df.columns:
        return pd.Series(fill_value, index=df.index, dtype="float64")

    series = pd.to_numeric(df[column], errors="coerce")
    if fill_value is not None:
        series = series.fillna(fill_value)
    return series


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create practical features that combine related housing information.

    These features are common in Ames Housing projects because buyers usually
    care about combined living space, total bathrooms, and the age/condition of
    the home more than each raw column in isolation.
    """
    df = df.copy()

    # TotalSF combines basement, first floor, and second floor square footage.
    df["TotalSF"] = (
        _numeric_series(df, "TotalBsmtSF")
        + _numeric_series(df, "1stFlrSF")
        + _numeric_series(df, "2ndFlrSF")
    )

    # TotalBathrooms counts full baths as 1 and half baths as 0.5.
    df["TotalBathrooms"] = (
        _numeric_series(df, "FullBath")
        + 0.5 * _numeric_series(df, "HalfBath")
        + _numeric_series(df, "BsmtFullBath")
        + 0.5 * _numeric_series(df, "BsmtHalfBath")
    )

    # HouseAge and YearsSinceRemodel use YrSold instead of the current year to
    # avoid leaking future information into a historical Kaggle dataset.
    if {"YrSold", "YearBuilt"}.issubset(df.columns):
        df["HouseAge"] = (
            _numeric_series(df, "YrSold", fill_value=None)
            - _numeric_series(df, "YearBuilt", fill_value=None)
        ).clip(lower=0)

    if {"YrSold", "YearRemodAdd"}.issubset(df.columns):
        df["YearsSinceRemodel"] = (
            _numeric_series(df, "YrSold", fill_value=None)
            - _numeric_series(df, "YearRemodAdd", fill_value=None)
        ).clip(lower=0)

    if {"YrSold", "GarageYrBlt"}.issubset(df.columns):
        df["GarageAge"] = (
            _numeric_series(df, "YrSold", fill_value=None)
            - _numeric_series(df, "GarageYrBlt", fill_value=None)
        ).clip(lower=0)

    # Binary flags help models distinguish "missing because not present" from
    # ordinary missing values after imputation.
    df["HasGarage"] = (
        (_numeric_series(df, "GarageArea") > 0) | (_numeric_series(df, "GarageCars") > 0)
    ).astype(int)
    df["HasBasement"] = (_numeric_series(df, "TotalBsmtSF") > 0).astype(int)
    df["HasPool"] = (_numeric_series(df, "PoolArea") > 0).astype(int)
    df["HasFireplace"] = (_numeric_series(df, "Fireplaces") > 0).astype(int)

    # Porches are split across several columns in Ames, so a combined outdoor
    # living area feature is easier for the model to learn from.
    df["TotalPorchSF"] = (
        _numeric_series(df, "OpenPorchSF")
        + _numeric_series(df, "EnclosedPorch")
        + _numeric_series(df, "3SsnPorch")
        + _numeric_series(df, "ScreenPorch")
    )

    numeric_engineered = [
        "TotalSF",
        "TotalBathrooms",
        "HouseAge",
        "YearsSinceRemodel",
        "GarageAge",
        "TotalPorchSF",
    ]
    for column in numeric_engineered:
        if column in df.columns:
            df[column] = df[column].replace([np.inf, -np.inf], np.nan)

    return df


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible transformer for final model pipelines."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "FeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return add_engineered_features(X)

