"""Train, compare, and export Bengaluru house price regression models."""

from __future__ import annotations

import json
import pathlib
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocessing import clean_dataset

ROOT = pathlib.Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "bengaluru_house_prices.csv"
ARTIFACTS_DIR = ROOT / "artifacts"

NUMERIC_FEATURES = ["total_sqft", "bhk", "bath", "balcony", "sqft_per_bhk"]
CATEGORICAL_FEATURES = ["location", "area_type", "availability_status"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_preprocessor(sparse_ohe: bool = True) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=sparse_ohe),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def build_candidates() -> dict[str, Pipeline]:
    return {
        "Ridge Regression": Pipeline(
            steps=[
                ("preprocess", build_preprocessor(sparse_ohe=True)),
                ("regressor", Ridge(alpha=1.5)),
            ]
        ),
        "Random Forest (log target)": Pipeline(
            steps=[
                ("preprocess", build_preprocessor(sparse_ohe=False)),
                (
                    "regressor",
                    TransformedTargetRegressor(
                        regressor=RandomForestRegressor(
                            n_estimators=220,
                            min_samples_leaf=2,
                            random_state=42,
                            n_jobs=-1,
                        ),
                        func=np.log1p,
                        inverse_func=np.expm1,
                    ),
                ),
            ]
        ),
        "Extra Trees (log target)": Pipeline(
            steps=[
                ("preprocess", build_preprocessor(sparse_ohe=False)),
                (
                    "regressor",
                    TransformedTargetRegressor(
                        regressor=ExtraTreesRegressor(
                            n_estimators=220,
                            min_samples_leaf=2,
                            random_state=42,
                            n_jobs=-1,
                        ),
                        func=np.log1p,
                        inverse_func=np.expm1,
                    ),
                ),
            ]
        ),
        "Hist Gradient Boosting (log target)": Pipeline(
            steps=[
                ("preprocess", build_preprocessor(sparse_ohe=False)),
                (
                    "regressor",
                    TransformedTargetRegressor(
                        regressor=HistGradientBoostingRegressor(
                            max_iter=350,
                            learning_rate=0.06,
                            max_depth=10,
                            min_samples_leaf=10,
                            random_state=42,
                        ),
                        func=np.log1p,
                        inverse_func=np.expm1,
                    ),
                ),
            ]
        ),
    }


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = pd.read_csv(DATA_PATH)
    cleaned_df, steps, valid_locations = clean_dataset(raw_df, min_location_count=10)

    X = cleaned_df[ALL_FEATURES]
    y = cleaned_df["price"].to_numpy(dtype=float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    candidates = build_candidates()

    results: list[dict[str, float | str]] = []
    fitted_models: dict[str, Pipeline] = {}
    test_predictions: dict[str, np.ndarray] = {}

    for name, pipeline in candidates.items():
        print(f"Evaluating: {name} ...")
        cv_scores = cross_val_score(
            pipeline, X_train, y_train, cv=cv, scoring="r2", n_jobs=1
        )
        pipeline.fit(X_train, y_train)
        preds = np.clip(pipeline.predict(X_test), a_min=1.0, a_max=None)

        r2 = float(r2_score(y_test, preds))
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(root_mean_squared_error(y_test, preds))
        mape = float(mean_absolute_percentage_error(y_test, preds) * 100.0)

        results.append(
            {
                "model": name,
                "cv_r2_mean": round(float(cv_scores.mean()), 4),
                "cv_r2_std": round(float(cv_scores.std()), 4),
                "test_r2": round(r2, 4),
                "test_mae_lakhs": round(mae, 2),
                "test_rmse_lakhs": round(rmse, 2),
                "test_mape_pct": round(mape, 2),
            }
        )
        fitted_models[name] = pipeline
        test_predictions[name] = preds
        print(
            f"  CV R2={cv_scores.mean():.4f} +/- {cv_scores.std():.4f} | "
            f"Test R2={r2:.4f} | MAE={mae:.2f}L | RMSE={rmse:.2f}L | MAPE={mape:.2f}%"
        )

    results.sort(key=lambda r: float(r["cv_r2_mean"]), reverse=True)
    best_name = str(results[0]["model"])
    best_model = fitted_models[best_name]
    best_preds = test_predictions[best_name]

    # Compute typical relative error interval (10th and 90th percentile of multiplicative ratios)
    ratios = y_test / np.clip(best_preds, a_min=1.0, a_max=None)
    low_mult = float(np.percentile(ratios, 15))
    high_mult = float(np.percentile(ratios, 85))

    # Refit best model on full cleaned dataset for final deployment
    best_model.fit(X, y)

    # Save holdout diagnostics from the selected model BEFORE full refit
    diagnostics_df = X_test.copy()
    diagnostics_df["actual_price"] = y_test
    diagnostics_df["predicted_price"] = np.round(best_preds, 2)
    diagnostics_df["residual"] = np.round(y_test - best_preds, 2)
    diagnostics_df["abs_pct_error"] = np.round(
        np.abs(y_test - best_preds) / np.clip(y_test, 1e-6, None) * 100.0, 2
    )
    diagnostics_df.to_csv(ARTIFACTS_DIR / "test_diagnostics.csv", index=False)

    # Per-location summary stats
    loc_stats_df = (
        cleaned_df.groupby("location")
        .agg(
            count=("price", "count"),
            median_price=("price", "median"),
            median_ppsf=("price_per_sqft", "median"),
            mean_ppsf=("price_per_sqft", "mean"),
            median_sqft=("total_sqft", "median"),
        )
        .reset_index()
    )
    loc_stats_df.to_csv(ARTIFACTS_DIR / "location_stats.csv", index=False)

    # Save cleaned dataset & model artifact
    cleaned_df.to_csv(ARTIFACTS_DIR / "cleaned_data.csv", index=False)
    joblib.dump(best_model, ARTIFACTS_DIR / "best_model.joblib")

    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "best_model": best_name,
        "features": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
        },
        "locations": valid_locations,
        "area_types": sorted(cleaned_df["area_type"].unique().tolist()),
        "availability_statuses": sorted(cleaned_df["availability_status"].unique().tolist()),
        "ranges": {
            "total_sqft_min": int(cleaned_df["total_sqft"].min()),
            "total_sqft_max": int(cleaned_df["total_sqft"].max()),
            "total_sqft_median": int(cleaned_df["total_sqft"].median()),
            "bhk_min": int(cleaned_df["bhk"].min()),
            "bhk_max": int(cleaned_df["bhk"].max()),
            "bath_min": int(cleaned_df["bath"].min()),
            "bath_max": int(cleaned_df["bath"].max()),
            "balcony_min": int(cleaned_df["balcony"].min()),
            "balcony_max": int(cleaned_df["balcony"].max()),
            "price_min": round(float(cleaned_df["price"].min()), 2),
            "price_max": round(float(cleaned_df["price"].max()), 2),
            "price_median": round(float(cleaned_df["price"].median()), 2),
        },
        "prediction_interval": {
            "low_multiplier": round(low_mult, 4),
            "high_multiplier": round(high_mult, 4),
            "description": "Empirical 70% prediction band (15th-85th percentile ratio on holdout set)",
        },
        "model_comparison": results,
        "pipeline_steps": steps,
        "raw_rows": int(len(raw_df)),
        "cleaned_rows": int(len(cleaned_df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }

    with (ARTIFACTS_DIR / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved best model: {best_name}")
    print(f"Artifacts written to: {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
