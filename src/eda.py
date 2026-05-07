"""Exploratory Data Analysis for the Ames Housing Dataset."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, OUTPUTS_DIR, TARGET_COLUMN
from src.features import add_engineered_features
from src.preprocessing import identify_feature_types
from src.utils import save_dataframe


def print_data_understanding(train_df: pd.DataFrame) -> None:
    """Print beginner-friendly dataset details."""
    numerical_features, categorical_features = identify_feature_types(train_df)

    print("Dataset shape:", train_df.shape)
    print("\nColumn names:")
    print(list(train_df.columns))
    print(f"\nNumber of numerical features: {len(numerical_features)}")
    print(f"Number of categorical features: {len(categorical_features)}")
    print("\nTarget variable:")
    print(
        "SalePrice is the final selling price of each house. "
        "Because this is a continuous numeric value, this is a regression problem."
    )
    print("\nTop missing values:")
    print(train_df.isna().sum().sort_values(ascending=False).head(20))


def missing_values_report(df: pd.DataFrame) -> pd.DataFrame:
    """Create a table showing missing counts and percentages."""
    missing_count = df.isna().sum()
    missing_percent = (missing_count / len(df)) * 100

    report = (
        pd.DataFrame({"missing_count": missing_count, "missing_percent": missing_percent})
        .query("missing_count > 0")
        .sort_values("missing_percent", ascending=False)
    )
    return report


def plot_missing_values(df: pd.DataFrame) -> None:
    """Save a bar chart of the columns with the most missing values."""
    report = missing_values_report(df).head(25)
    save_dataframe(report.reset_index(names="feature"), OUTPUTS_DIR / "missing_values_report.csv")

    if report.empty:
        return

    plt.figure(figsize=(12, 7))
    sns.barplot(data=report.reset_index(names="feature"), x="missing_percent", y="feature", color="#3b82f6")
    plt.title("Top Missing Values by Feature")
    plt.xlabel("Missing Percentage")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "missing_values.png", dpi=150)
    plt.close()


def plot_saleprice_distribution(df: pd.DataFrame) -> None:
    """Save SalePrice distribution plots before and after log transformation."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.histplot(df[TARGET_COLUMN], kde=True, ax=axes[0], color="#2563eb")
    axes[0].set_title("SalePrice Distribution")
    axes[0].set_xlabel("SalePrice")

    sns.histplot(np.log1p(df[TARGET_COLUMN]), kde=True, ax=axes[1], color="#16a34a")
    axes[1].set_title("Log SalePrice Distribution")
    axes[1].set_xlabel("log(SalePrice)")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "saleprice_distribution.png", dpi=150)
    plt.close()


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """Save a heatmap for the strongest numerical correlations with SalePrice."""
    numerical_df = df.select_dtypes(include="number")
    correlation = numerical_df.corr(numeric_only=True)

    if TARGET_COLUMN not in correlation.columns:
        return

    top_features = correlation[TARGET_COLUMN].abs().sort_values(ascending=False).head(16).index

    plt.figure(figsize=(12, 10))
    sns.heatmap(
        correlation.loc[top_features, top_features],
        cmap="vlag",
        center=0,
        annot=True,
        fmt=".2f",
        linewidths=0.5,
    )
    plt.title("Correlation Heatmap: Top Features vs SalePrice")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()


def plot_feature_relationships(df: pd.DataFrame) -> None:
    """Save plots showing how important features relate to SalePrice."""
    engineered_df = add_engineered_features(df)

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    sns.scatterplot(data=engineered_df, x="GrLivArea", y=TARGET_COLUMN, ax=axes[0, 0], alpha=0.65)
    axes[0, 0].set_title("Above-Ground Living Area vs SalePrice")

    sns.boxplot(data=engineered_df, x="OverallQual", y=TARGET_COLUMN, ax=axes[0, 1], color="#93c5fd")
    axes[0, 1].set_title("Overall Quality vs SalePrice")

    sns.scatterplot(data=engineered_df, x="TotalSF", y=TARGET_COLUMN, ax=axes[1, 0], alpha=0.65, color="#16a34a")
    axes[1, 0].set_title("Total Square Footage vs SalePrice")

    neighborhood_order = (
        engineered_df.groupby("Neighborhood")[TARGET_COLUMN]
        .median()
        .sort_values(ascending=False)
        .head(12)
        .index
    )
    sns.boxplot(
        data=engineered_df[engineered_df["Neighborhood"].isin(neighborhood_order)],
        x="Neighborhood",
        y=TARGET_COLUMN,
        order=neighborhood_order,
        ax=axes[1, 1],
        color="#bfdbfe",
    )
    axes[1, 1].set_title("Top Neighborhoods by Median SalePrice")
    axes[1, 1].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_relationships.png", dpi=150)
    plt.close()


def plot_outlier_detection(df: pd.DataFrame) -> None:
    """Save scatter plots that make unusual observations easy to inspect."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.scatterplot(data=df, x="GrLivArea", y=TARGET_COLUMN, ax=axes[0], alpha=0.65)
    axes[0].axvline(4000, color="#dc2626", linestyle="--", label="Potential outlier threshold")
    axes[0].set_title("Outlier Check: GrLivArea")
    axes[0].legend()

    sns.scatterplot(data=df, x="LotArea", y=TARGET_COLUMN, ax=axes[1], alpha=0.65, color="#0f766e")
    axes[1].set_title("Outlier Check: LotArea")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "outlier_detection.png", dpi=150)
    plt.close()


def run_eda(train_df: pd.DataFrame) -> None:
    """Run all EDA steps and save charts to outputs/figures."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    print_data_understanding(train_df)
    plot_missing_values(train_df)
    plot_saleprice_distribution(train_df)
    plot_correlation_heatmap(train_df)
    plot_feature_relationships(train_df)
    plot_outlier_detection(train_df)
