"""Model training, comparison, tuning, and feature importance."""

from __future__ import annotations

import json
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    FEATURE_IMPORTANCE_PATH,
    FIGURES_DIR,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    MODEL_RESULTS_PATH,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    TARGET_COLUMN,
    VALIDATION_SIZE,
)
from src.features import FeatureEngineer, add_engineered_features
from src.preprocessing import build_preprocessor, identify_feature_types, remove_extreme_outliers
from src.utils import save_dataframe

try:
    from xgboost import XGBRegressor

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBRegressor = None
    XGBOOST_AVAILABLE = False


def get_candidate_models() -> dict[str, Any]:
    """Return baseline and advanced regression models for comparison."""
    models: dict[str, Any] = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=400,
            learning_rate=0.04,
            max_depth=3,
            random_state=RANDOM_STATE,
        ),
    }

    if XGBOOST_AVAILABLE:
        models["XGBoost Regressor"] = XGBRegressor(
            n_estimators=600,
            learning_rate=0.03,
            max_depth=3,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            eval_metric="rmse",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    return models


def build_model_pipeline(
    regressor: Any,
    numerical_features: list[str],
    categorical_features: list[str],
) -> TransformedTargetRegressor:
    """Build a full modeling pipeline, including target log transformation."""
    preprocessor = build_preprocessor(numerical_features, categorical_features)

    feature_pipeline = Pipeline(
        steps=[
            ("feature_engineering", FeatureEngineer()),
            ("preprocessor", preprocessor),
            ("model", regressor),
        ]
    )

    # SalePrice is right-skewed. Training on log1p(SalePrice) often improves
    # regression stability, while TransformedTargetRegressor returns predictions
    # in the original dollar scale.
    return TransformedTargetRegressor(
        regressor=feature_pipeline,
        func=np.log1p,
        inverse_func=np.expm1,
        check_inverse=False,
    )


def evaluate_predictions(y_true: pd.Series, predictions: np.ndarray) -> dict[str, float]:
    """Calculate regression metrics in the original SalePrice scale."""
    clipped_predictions = np.clip(predictions, a_min=0, a_max=None)
    rmse = float(np.sqrt(mean_squared_error(y_true, clipped_predictions)))
    mae = float(mean_absolute_error(y_true, clipped_predictions))
    r2 = float(r2_score(y_true, clipped_predictions))
    return {"RMSE": rmse, "MAE": mae, "R2": r2}


def compare_models(
    X_train: pd.DataFrame,
    X_valid: pd.DataFrame,
    y_train: pd.Series,
    y_valid: pd.Series,
    numerical_features: list[str],
    categorical_features: list[str],
) -> tuple[pd.DataFrame, dict[str, TransformedTargetRegressor]]:
    """Train all candidate models and compare validation performance."""
    results = []
    fitted_models: dict[str, TransformedTargetRegressor] = {}

    for model_name, regressor in get_candidate_models().items():
        print(f"Training {model_name}...")
        pipeline = build_model_pipeline(regressor, numerical_features, categorical_features)
        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_valid)
        metrics = evaluate_predictions(y_valid, predictions)
        metrics["Model"] = model_name

        results.append(metrics)
        fitted_models[model_name] = pipeline

    results_df = pd.DataFrame(results)[["Model", "RMSE", "MAE", "R2"]].sort_values("RMSE")
    return results_df, fitted_models


def tune_advanced_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    numerical_features: list[str],
    categorical_features: list[str],
) -> tuple[str, TransformedTargetRegressor, dict[str, Any], float]:
    """Tune one advanced model with RandomizedSearchCV."""
    if XGBOOST_AVAILABLE:
        model_name = "Tuned XGBoost Regressor"
        regressor = XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        param_distributions = {
            "regressor__model__n_estimators": [300, 500, 700, 900],
            "regressor__model__learning_rate": [0.02, 0.03, 0.05, 0.08],
            "regressor__model__max_depth": [2, 3, 4, 5],
            "regressor__model__subsample": [0.75, 0.85, 1.0],
            "regressor__model__colsample_bytree": [0.75, 0.85, 1.0],
            "regressor__model__reg_lambda": [0.5, 1.0, 2.0, 5.0],
        }
    else:
        model_name = "Tuned Gradient Boosting Regressor"
        regressor = GradientBoostingRegressor(random_state=RANDOM_STATE)
        param_distributions = {
            "regressor__model__n_estimators": [200, 400, 600, 800],
            "regressor__model__learning_rate": [0.02, 0.04, 0.06, 0.08],
            "regressor__model__max_depth": [2, 3, 4],
            "regressor__model__min_samples_split": [2, 5, 10],
            "regressor__model__min_samples_leaf": [1, 2, 4],
        }

    pipeline = build_model_pipeline(regressor, numerical_features, categorical_features)

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=15,
        scoring="neg_root_mean_squared_error",
        cv=3,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=1,
    )

    search.fit(X_train, y_train)
    best_cv_rmse = float(-search.best_score_)
    return model_name, search.best_estimator_, search.best_params_, best_cv_rmse


def plot_model_comparison(results_df: pd.DataFrame) -> None:
    """Save clear charts comparing model metrics."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    metric_titles = {"RMSE": "Lower is Better", "MAE": "Lower is Better", "R2": "Higher is Better"}

    for axis, metric in zip(axes, ["RMSE", "MAE", "R2"]):
        sns.barplot(data=results_df, x=metric, y="Model", ax=axis, color="#2563eb")
        axis.set_title(f"{metric} ({metric_titles[metric]})")
        axis.set_ylabel("")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_comparison.png", dpi=150)
    plt.close()


def get_feature_importance(model: TransformedTargetRegressor, top_n: int = 30) -> pd.DataFrame:
    """Extract feature importance from tree models or coefficients from linear models."""
    fitted_pipeline = model.regressor_
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    estimator = fitted_pipeline.named_steps["model"]

    feature_names = preprocessor.get_feature_names_out()

    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
        importance_label = "importance"
    elif hasattr(estimator, "coef_"):
        importances = np.abs(estimator.coef_).ravel()
        importance_label = "absolute_coefficient"
    else:
        return pd.DataFrame(columns=["feature", "importance"])

    importance_df = (
        pd.DataFrame({"feature": feature_names, importance_label: importances})
        .rename(columns={importance_label: "importance"})
        .sort_values("importance", ascending=False)
        .head(top_n)
    )
    return importance_df


def plot_feature_importance(importance_df: pd.DataFrame) -> None:
    """Save a horizontal feature importance chart."""
    if importance_df.empty:
        return

    plt.figure(figsize=(12, 8))
    sns.barplot(data=importance_df, x="importance", y="feature", color="#16a34a")
    plt.title("Most Important Features Affecting House Prices")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_importance.png", dpi=150)
    plt.close()


def run_training_workflow(
    train_df: pd.DataFrame,
    tune: bool = True,
) -> tuple[TransformedTargetRegressor, pd.DataFrame, pd.DataFrame]:
    """Run preprocessing, model comparison, tuning, final training, and saving."""
    cleaned_train_df = remove_extreme_outliers(train_df)
    removed_rows = len(train_df) - len(cleaned_train_df)
    print(f"Removed {removed_rows} extreme outlier row(s).")
    save_dataframe(cleaned_train_df, PROCESSED_DATA_DIR / "cleaned_train.csv")

    X = cleaned_train_df.drop(columns=[TARGET_COLUMN])
    y = cleaned_train_df[TARGET_COLUMN]

    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
    )

    engineered_sample = add_engineered_features(X_train)
    numerical_features, categorical_features = identify_feature_types(engineered_sample)

    print(f"Numerical features after engineering: {len(numerical_features)}")
    print(f"Categorical features after engineering: {len(categorical_features)}")

    results_df, fitted_models = compare_models(
        X_train,
        X_valid,
        y_train,
        y_valid,
        numerical_features,
        categorical_features,
    )

    tuning_summary: dict[str, Any] | None = None
    if tune:
        print("Running hyperparameter tuning...")
        tuned_name, tuned_model, best_params, best_cv_rmse = tune_advanced_model(
            X_train,
            y_train,
            numerical_features,
            categorical_features,
        )
        tuned_predictions = tuned_model.predict(X_valid)
        tuned_metrics = evaluate_predictions(y_valid, tuned_predictions)
        tuned_metrics["Model"] = tuned_name

        results_df = (
            pd.concat([results_df, pd.DataFrame([tuned_metrics])], ignore_index=True)
            .sort_values("RMSE")
            .reset_index(drop=True)
        )
        fitted_models[tuned_name] = tuned_model
        tuning_summary = {
            "model": tuned_name,
            "best_cv_rmse": best_cv_rmse,
            "best_params": best_params,
        }

    save_dataframe(results_df, MODEL_RESULTS_PATH)
    plot_model_comparison(results_df)

    best_model_name = str(results_df.iloc[0]["Model"])
    best_validation_model = fitted_models[best_model_name]

    # Refit the selected model on all cleaned training data before saving it.
    final_model = clone(best_validation_model)
    final_model.fit(X, y)
    joblib.dump(final_model, MODEL_PATH)

    importance_df = get_feature_importance(final_model)
    save_dataframe(importance_df, FEATURE_IMPORTANCE_PATH)
    plot_feature_importance(importance_df)

    metadata = {
        "best_model": best_model_name,
        "model_path": str(MODEL_PATH),
        "training_rows": int(len(cleaned_train_df)),
        "removed_outlier_rows": int(removed_rows),
        "target": TARGET_COLUMN,
        "validation_size": VALIDATION_SIZE,
        "random_state": RANDOM_STATE,
        "tuning_summary": tuning_summary,
        "results": results_df.to_dict(orient="records"),
    }
    MODEL_METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return final_model, results_df, importance_df
