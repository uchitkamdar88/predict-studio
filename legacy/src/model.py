"""
src/model.py
============
BMW Sales Prediction — Multi-Model Training, Evaluation, & Persistence Pipeline.

Supported Architectures
-----------------------
1. Linear Regression  (Baseline OLS)
2. Ridge              (L2 regularized with StandardScaler)
3. Random Forest      (Size-optimized ensemble bagging with Decision Trees)
4. Gradient Boosting  (Iterative boosting with trees)
5. SVR                (Support Vector Regressor with StandardScaler)
6. Bagging            (Size-optimized BaggingRegressor with DecisionTree base)
7. AdaBoost           (AdaBoostRegressor with adaptive weighting)

Includes:
  - 5-fold cross-validation & held-out 20% random test evaluation
  - Time-aware sanity check (train 2022-2024, test 2025)
  - Conformalized 80% quantile Gradient Boosting prediction intervals
  - Permutation feature importance on the held-out test split
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    AdaBoostRegressor,
    BaggingRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from src.data_processing import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    clean_dataset,
    load_data,
    preprocess_for_training,
)
from src.paths import resolve_project_path

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Model Registry Configuration
# Each item: (name, estimator, param_grid, needs_scaling)
# ─────────────────────────────────────────────────────────────────────────────
MODEL_REGISTRY: list[tuple[str, Any, dict[str, list[Any]], bool]] = [
    (
        "Linear Regression",
        LinearRegression(),
        {},
        False,
    ),
    (
        "Ridge",
        Ridge(),
        {"model__alpha": [0.1, 1.0, 10.0]},
        True,
    ),
    (
        "Random Forest",
        RandomForestRegressor(random_state=42, n_jobs=-1),
        {
            "model__n_estimators": [50],
            "model__max_depth": [14],
        },
        False,
    ),
    (
        "Gradient Boosting",
        GradientBoostingRegressor(random_state=42),
        {
            "model__n_estimators": [200],
            "model__learning_rate": [0.1],
            "model__max_depth": [5],
        },
        False,
    ),
    (
        "SVR",
        SVR(),
        {
            "model__C": [100.0],
            "model__epsilon": [1.0],
            "model__kernel": ["rbf"],
        },
        True,
    ),
    (
        "Bagging",
        BaggingRegressor(
            estimator=DecisionTreeRegressor(
                max_depth=12,
                min_samples_leaf=2,
                random_state=42,
            ),
            random_state=42,
            n_jobs=-1,
        ),
        {
            "model__n_estimators": [40],
            "model__max_samples": [0.8],
        },
        False,
    ),
    (
        "AdaBoost",
        AdaBoostRegressor(
            estimator=DecisionTreeRegressor(max_depth=4, random_state=42),
            random_state=42,
        ),
        {
            "model__n_estimators": [100],
            "model__learning_rate": [0.1],
            "model__loss": ["linear"],
        },
        False,
    ),
]

CV_FOLDS: int = 5
JOBLIB_COMPRESS_LEVEL: int = 3


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline Builders & Training Helpers
# ─────────────────────────────────────────────────────────────────────────────
def _build_pipeline(estimator: Any, needs_scaling: bool) -> Pipeline:
    """Wrap estimator in an sklearn Pipeline, optionally prepending StandardScaler."""
    steps = []
    if needs_scaling:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)


def _train_one(
    name: str,
    estimator: Any,
    param_grid: dict[str, list[Any]],
    needs_scaling: bool,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Train a single model with 5-fold cross-validation and hyperparameter selection."""
    pipeline = _build_pipeline(estimator, needs_scaling)
    kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)

    if param_grid:
        has_search = any(len(v) > 1 for v in param_grid.values() if hasattr(v, "__len__"))
        if has_search:
            search = GridSearchCV(
                pipeline,
                param_grid,
                cv=kf,
                scoring=["neg_mean_squared_error", "r2"],
                refit="neg_mean_squared_error",
                n_jobs=-1,
            )
            search.fit(X_train, y_train)
            best_pipeline = search.best_estimator_
            best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}

            best_idx = search.best_index_
            fold_r2 = np.array(
                [search.cv_results_[f"split{i}_test_r2"][best_idx] for i in range(CV_FOLDS)]
            )
            cv_r2_mean = float(np.mean(fold_r2))
            cv_r2_std = float(np.std(fold_r2))
        else:
            fixed_params = {k: v[0] if isinstance(v, list) else v for k, v in param_grid.items()}
            pipeline.set_params(**fixed_params)
            best_pipeline = pipeline
            best_params = {k.replace("model__", ""): v for k, v in fixed_params.items()}

            cv_results = cross_validate(
                best_pipeline,
                X_train,
                y_train,
                cv=kf,
                scoring="r2",
                n_jobs=-1,
                return_train_score=False,
            )
            cv_r2_mean = float(np.mean(cv_results["test_score"]))
            cv_r2_std = float(np.std(cv_results["test_score"]))
    else:
        best_pipeline = pipeline
        best_params = {}
        cv_results = cross_validate(
            best_pipeline,
            X_train,
            y_train,
            cv=kf,
            scoring="r2",
            n_jobs=-1,
            return_train_score=False,
        )
        cv_r2_mean = float(np.mean(cv_results["test_score"]))
        cv_r2_std = float(np.std(cv_results["test_score"]))

    best_pipeline.fit(X_train, y_train)

    y_pred = best_pipeline.predict(X_test)
    residuals = y_test.to_numpy(dtype=float) - np.asarray(y_pred, dtype=float)
    abs_residuals = np.abs(residuals)

    mae = float(mean_absolute_error(y_test, y_pred))
    mse = float(mean_squared_error(y_test, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_test, y_pred))

    return {
        "name": name,
        "best_params": best_params,
        "cv_r2_mean": cv_r2_mean,
        "cv_r2_std": cv_r2_std,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "residual_std": float(np.std(residuals)),
        "interval_half_width_80": float(np.quantile(abs_residuals, 0.80)),
        "fitted_model": best_pipeline,
        "y_pred": y_pred,
    }


def _evaluate_temporal_split(
    processed_df: pd.DataFrame,
    trained_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Time-aware sanity check: train on historical years (<= 2024) and evaluate
    out-of-time on 2025 to verify temporal stability without future leakage.
    """
    train_df = processed_df[processed_df["Year"] <= 2024]
    test_df = processed_df[processed_df["Year"] == 2025]
    if train_df.empty or test_df.empty:
        return {"train_years": [], "test_year": None, "models": []}

    X_tr = train_df[FEATURE_COLUMNS]
    y_tr = train_df[TARGET_COLUMN]
    X_te = test_df[FEATURE_COLUMNS]
    y_te = test_df[TARGET_COLUMN]

    temporal_models: list[dict[str, Any]] = []
    for res in trained_results:
        model_clone = clone(res["fitted_model"])
        model_clone.fit(X_tr, y_tr)
        preds = model_clone.predict(X_te)
        mse = float(mean_squared_error(y_te, preds))
        temporal_models.append(
            {
                "name": res["name"],
                "MAE": float(mean_absolute_error(y_te, preds)),
                "RMSE": float(np.sqrt(mse)),
                "R2": float(r2_score(y_te, preds)),
            }
        )

    return {
        "train_years": "2022–2024",
        "test_year": 2025,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "models": temporal_models,
    }


def _fit_conformal_quantile_intervals(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[GradientBoostingRegressor, GradientBoostingRegressor, dict[str, float]]:
    """
    Fit 10th and 90th quantile Gradient Boosting models on a calibration split
    and compute conformalized interval calibration margin for ~80% coverage.
    """
    X_qtr, X_qcal, y_qtr, y_qcal = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42
    )

    q_low = GradientBoostingRegressor(
        loss="quantile",
        alpha=0.10,
        n_estimators=150,
        learning_rate=0.08,
        max_depth=4,
        random_state=42,
    )
    q_high = GradientBoostingRegressor(
        loss="quantile",
        alpha=0.90,
        n_estimators=150,
        learning_rate=0.08,
        max_depth=4,
        random_state=42,
    )
    q_low.fit(X_qtr, y_qtr)
    q_high.fit(X_qtr, y_qtr)

    cal_low = q_low.predict(X_qcal)
    cal_high = q_high.predict(X_qcal)
    y_cal = y_qcal.to_numpy(dtype=float)

    # Conformalized Quantile Regression (Romano et al., 2019)
    scores = np.maximum(cal_low - y_cal, y_cal - cal_high)
    n_cal = len(scores)
    q_level = min(1.0, (1.0 - 0.20) * (1.0 + 1.0 / n_cal))
    conformal_margin = float(max(0.0, np.quantile(scores, q_level)))

    # Refit on full X_train for production inference
    q_low.fit(X_train, y_train)
    q_high.fit(X_train, y_train)

    test_low = np.maximum(0.0, q_low.predict(X_test) - conformal_margin)
    test_high = q_high.predict(X_test) + conformal_margin
    y_te_arr = y_test.to_numpy(dtype=float)
    empirical_coverage = float(np.mean((y_te_arr >= test_low) & (y_te_arr <= test_high)))
    mean_half_width = float(np.mean((test_high - test_low) / 2.0))

    meta = {
        "target_coverage": 0.80,
        "conformal_margin": conformal_margin,
        "empirical_test_coverage": empirical_coverage,
        "mean_half_width": mean_half_width,
    }
    return q_low, q_high, meta


def _compute_feature_importance(
    best_model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    processed_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute held-out test permutation importance and feature reference medians."""
    perm = permutation_importance(
        best_model,
        X_test,
        y_test,
        n_repeats=10,
        random_state=42,
        scoring="r2",
        n_jobs=-1,
    )

    items = []
    for idx, col in enumerate(FEATURE_COLUMNS):
        items.append(
            {
                "feature": col,
                "importance_mean": float(perm.importances_mean[idx]),
                "importance_std": float(perm.importances_std[idx]),
            }
        )
    items.sort(key=lambda d: d["importance_mean"], reverse=True)

    medians = {
        col: float(processed_df[col].median())
        for col in ["Price", "Year", "Marketing_Spend", "Showroom_Visitors", "Test_Drive_Bookings"]
    }
    return {
        "permutation_importance": items,
        "feature_medians": medians,
        "target_mean": float(processed_df[TARGET_COLUMN].mean()),
    }


def _resolve_best_model_index(models_dir: Path) -> tuple[int, str]:
    """Read best model index and name from ``best_model_name.json``."""
    bmn_path = models_dir / "best_model_name.json"
    default_idx = 4
    default_name = "Gradient Boosting"
    if not bmn_path.is_file():
        return default_idx, default_name

    with bmn_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    best_name = str(payload.get("best_model_name", default_name))
    if "best_model_index" in payload:
        return int(payload["best_model_index"]), best_name

    for idx, (reg_name, _, _, _) in enumerate(MODEL_REGISTRY, start=1):
        if reg_name == best_name:
            return idx, best_name
    return default_idx, best_name


# ─────────────────────────────────────────────────────────────────────────────
# Public Training & Retrieval API
# ─────────────────────────────────────────────────────────────────────────────
def train_model(
    data_path: str | Path = "data/bmw_sales_data.csv",
    models_dir: str | Path = "models",
) -> tuple[Any, Any, Any, dict[str, float], np.ndarray, np.ndarray, list[dict[str, Any]], str]:
    """
    Train and evaluate all registered models, compute temporal check, conformal
    prediction intervals, and permutation feature importance.
    """
    resolved_data = resolve_project_path(data_path, "data/bmw_sales_data.csv")
    resolved_models = resolve_project_path(models_dir, "models")
    resolved_models.mkdir(parents=True, exist_ok=True)

    logger.info("Starting model training pipeline with data from: %s", resolved_data)

    df = load_data(resolved_data)
    cleaned_df, _ = clean_dataset(df)
    processed_df, le_model, le_city = preprocess_for_training(cleaned_df)

    X = processed_df[FEATURE_COLUMNS]
    y = processed_df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    all_results: list[dict[str, Any]] = []
    for name, estimator, param_grid, needs_scaling in MODEL_REGISTRY:
        logger.info("Training candidate model: %s", name)
        res = _train_one(
            name,
            estimator,
            param_grid,
            needs_scaling,
            X_train,
            y_train,
            X_test,
            y_test,
        )
        all_results.append(res)
        logger.info(
            "  %s -> CV R2: %.4f (+/- %.4f) | Test R2: %.4f",
            name,
            res["cv_r2_mean"],
            res["cv_r2_std"],
            res["R2"],
        )

    best_idx, best_result = max(
        enumerate(all_results, start=1),
        key=lambda item: item[1]["cv_r2_mean"],
    )
    best_model = best_result["fitted_model"]
    best_model_name = best_result["name"]
    y_pred_best = best_result["y_pred"]

    best_metrics = {
        "MAE": best_result["MAE"],
        "MSE": best_result["MSE"],
        "RMSE": best_result["RMSE"],
        "R2": best_result["R2"],
        "interval_half_width_80": best_result["interval_half_width_80"],
    }

    # Persist numbered models only (model_1.pkl .. model_7.pkl) with compress=3
    for idx, r in enumerate(all_results, start=1):
        model_path = resolved_models / f"model_{idx}.pkl"
        joblib.dump(r["fitted_model"], model_path, compress=JOBLIB_COMPRESS_LEVEL)

    with (resolved_models / "best_model_name.json").open("w", encoding="utf-8") as f:
        json.dump(
            {"best_model_name": best_model_name, "best_model_index": best_idx},
            f,
            indent=2,
        )

    joblib.dump(
        le_model,
        resolved_models / "label_encoder_model.pkl",
        compress=JOBLIB_COMPRESS_LEVEL,
    )
    joblib.dump(
        le_city,
        resolved_models / "label_encoder_city.pkl",
        compress=JOBLIB_COMPRESS_LEVEL,
    )

    with (resolved_models / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(best_metrics, f, indent=2)

    serialisable = [
        {k: v for k, v in r.items() if k not in ("fitted_model", "y_pred")}
        for r in all_results
    ]
    with (resolved_models / "all_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(serialisable, f, indent=2)

    # Temporal sanity check (2022-2024 -> 2025)
    logger.info("Running temporal split evaluation (2022-2024 -> 2025)...")
    temporal_metrics = _evaluate_temporal_split(processed_df, all_results)
    with (resolved_models / "temporal_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(temporal_metrics, f, indent=2)

    # Conformalized quantile intervals
    logger.info("Fitting conformalized quantile interval models...")
    q_low, q_high, q_meta = _fit_conformal_quantile_intervals(X_train, y_train, X_test, y_test)
    joblib.dump(q_low, resolved_models / "quantile_low.pkl", compress=JOBLIB_COMPRESS_LEVEL)
    joblib.dump(q_high, resolved_models / "quantile_high.pkl", compress=JOBLIB_COMPRESS_LEVEL)
    with (resolved_models / "quantile_calibration.json").open("w", encoding="utf-8") as f:
        json.dump(q_meta, f, indent=2)

    # Permutation feature importance
    logger.info("Computing permutation feature importance...")
    fi_payload = _compute_feature_importance(best_model, X_test, y_test, processed_df)
    with (resolved_models / "feature_importance.json").open("w", encoding="utf-8") as f:
        json.dump(fi_payload, f, indent=2)

    logger.info(
        "Model pipeline complete. Best model: %s (#%d, CV R2 = %.4f, 80%% cov = %.1f%%)",
        best_model_name,
        best_idx,
        best_result["cv_r2_mean"],
        q_meta["empirical_test_coverage"] * 100,
    )

    return (
        best_model,
        le_model,
        le_city,
        best_metrics,
        y_test.values,
        y_pred_best,
        serialisable,
        best_model_name,
    )


def load_evaluation_artifacts(models_dir: str | Path = "models") -> dict[str, Any]:
    """
    Load optional diagnostic JSON artifacts (temporal_metrics, feature_importance,
    quantile_calibration) if available.
    """
    resolved_models = resolve_project_path(models_dir, "models")
    artifacts: dict[str, Any] = {
        "temporal_metrics": {},
        "feature_importance": {},
        "quantile_calibration": {},
    }
    mapping = {
        "temporal_metrics": "temporal_metrics.json",
        "feature_importance": "feature_importance.json",
        "quantile_calibration": "quantile_calibration.json",
    }
    for key, fname in mapping.items():
        fpath = resolved_models / fname
        if fpath.is_file():
            with fpath.open("r", encoding="utf-8") as f:
                artifacts[key] = json.load(f)
    return artifacts


def get_model_and_encoders(
    models_dir: str | Path = "models",
    data_path: str | Path = "data/bmw_sales_data.csv",
    auto_train: bool = False,
) -> tuple[Any, Any, Any, dict[str, float], np.ndarray, np.ndarray, list[dict[str, Any]], str]:
    """
    Load saved production best model and encoders using project-relative paths.

    Raises ``FileNotFoundError`` when required artifacts are missing unless
    ``auto_train=True`` is explicitly passed.
    """
    resolved_models = resolve_project_path(models_dir, "models")
    resolved_data = resolve_project_path(data_path, "data/bmw_sales_data.csv")

    best_idx, best_model_name = _resolve_best_model_index(resolved_models)
    best_model_path = resolved_models / f"model_{best_idx}.pkl"
    if not best_model_path.is_file():
        legacy_best = resolved_models / "best_model.pkl"
        if legacy_best.is_file():
            best_model_path = legacy_best

    le_model_path = resolved_models / "label_encoder_model.pkl"
    le_city_path = resolved_models / "label_encoder_city.pkl"
    required_files = [best_model_path, le_model_path, le_city_path]

    def _is_valid(path: Path) -> bool:
        return path.is_file() and path.stat().st_size > 0

    missing = [str(f) for f in required_files if not _is_valid(f)]
    if missing:
        if auto_train:
            logger.warning("Artifacts missing (%s). Running training pipeline.", missing)
            return train_model(data_path=resolved_data, models_dir=resolved_models)
        raise FileNotFoundError(
            "Required model artifacts are missing: "
            + ", ".join(missing)
            + ". Run `python -m src.train` to generate them."
        )

    model = joblib.load(best_model_path)
    le_model = joblib.load(le_model_path)
    le_city = joblib.load(le_city_path)

    df = load_data(resolved_data)
    cleaned_df, _ = clean_dataset(df)
    processed_df, _, _ = preprocess_for_training(cleaned_df)

    X = processed_df[FEATURE_COLUMNS]
    y = processed_df[TARGET_COLUMN]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    y_pred = model.predict(X_test)

    residuals = y_test.to_numpy(dtype=float) - np.asarray(y_pred, dtype=float)
    metrics = {
        "MAE": float(mean_absolute_error(y_test, y_pred)),
        "MSE": float(mean_squared_error(y_test, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "R2": float(r2_score(y_test, y_pred)),
        "interval_half_width_80": float(np.quantile(np.abs(residuals), 0.80)),
    }

    all_metrics_path = resolved_models / "all_metrics.json"
    all_results: list[dict[str, Any]] = []
    if all_metrics_path.is_file():
        with all_metrics_path.open("r", encoding="utf-8") as f:
            all_results = json.load(f)

    return (
        model,
        le_model,
        le_city,
        metrics,
        y_test.values,
        y_pred,
        all_results,
        best_model_name,
    )


def retrain_model(
    data_path: str | Path = "data/bmw_sales_data.csv",
    models_dir: str | Path = "models",
) -> tuple[Any, Any, Any, dict[str, float], np.ndarray, np.ndarray, list[dict[str, Any]], str]:
    """Force an explicit full retrain of all models."""
    return train_model(data_path=data_path, models_dir=models_dir)
