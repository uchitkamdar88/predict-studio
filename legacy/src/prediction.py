"""
src/prediction.py
=================
Production inference, interval estimation, and local explanation service for
BMW Sales Prediction. Supports single-record inference, bulk CSV scoring,
calibrated prediction intervals, and multi-year scenario forecasting.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from src.data_processing import FEATURE_COLUMNS, normalize_feature_columns
from src.paths import resolve_project_path

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Model Registry Metadata
# ─────────────────────────────────────────────────────────────────────────────
MODEL_NAMES: dict[int, str] = {
    1: "Linear Regression",
    2: "Ridge",
    3: "Random Forest",
    4: "Gradient Boosting",
    5: "SVR",
    6: "Bagging",
    7: "AdaBoost",
}

NAME_TO_INDEX: dict[str, int] = {name.lower(): idx for idx, name in MODEL_NAMES.items()}
NAME_TO_INDEX.update(
    {
        "adaboost": 7,
        "ada_boost": 7,
        "bagging": 6,
        "rf": 3,
        "random_forest": 3,
        "gbm": 4,
        "gradient_boosting": 4,
        "lr": 1,
        "linear_regression": 1,
        "ridge": 2,
        "svr": 5,
    }
)


def _resolve_best_target(models_path: Path) -> Path:
    """Resolve the best model artifact path from ``best_model_name.json``."""
    bmn_path = models_path / "best_model_name.json"
    if bmn_path.is_file():
        with bmn_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        if "best_model_index" in payload:
            idx_candidate = models_path / f"model_{int(payload['best_model_index'])}.pkl"
            if idx_candidate.is_file():
                return idx_candidate
        best_name = str(payload.get("best_model_name", "")).strip().lower()
        if best_name in NAME_TO_INDEX:
            name_candidate = models_path / f"model_{NAME_TO_INDEX[best_name]}.pkl"
            if name_candidate.is_file():
                return name_candidate

    legacy_best = models_path / "best_model.pkl"
    if legacy_best.is_file():
        return legacy_best
    return models_path / "model_4.pkl"


# ─────────────────────────────────────────────────────────────────────────────
# Model Loading Service
# ─────────────────────────────────────────────────────────────────────────────
def load_model(
    model_identifier: str | int = "best",
    models_dir: str | Path = "models",
) -> Any:
    """
    Load a trained model pipeline by index, name, or filename.

    Raises
    ------
    FileNotFoundError
        If the requested model file is missing.
    """
    resolved_dir = resolve_project_path(models_dir, "models")

    if isinstance(model_identifier, int):
        target_path = resolved_dir / f"model_{model_identifier}.pkl"
    else:
        ident_str = str(model_identifier).strip().lower()
        if ident_str in ("best", "best_model", "best_model.pkl", "default"):
            target_path = _resolve_best_target(resolved_dir)
        elif ident_str.startswith("model_") and ident_str.endswith(".pkl"):
            target_path = resolved_dir / ident_str
        elif ident_str.startswith("model_"):
            target_path = resolved_dir / f"{ident_str}.pkl"
        elif ident_str in NAME_TO_INDEX:
            idx = NAME_TO_INDEX[ident_str]
            target_path = resolved_dir / f"model_{idx}.pkl"
        elif (resolved_dir / ident_str).exists():
            target_path = resolved_dir / ident_str
        else:
            target_path = resolved_dir / f"{ident_str}.pkl"

    if not target_path.is_file():
        raise FileNotFoundError(
            f"Model artifact not found at '{target_path}'. Please run `python -m src.train` first."
        )

    return joblib.load(target_path)


def load_interval_context(models_dir: str | Path = "models") -> dict[str, Any]:
    """
    Load conformalized quantile models (for Gradient Boosting) and per-model
    residual half-widths for prediction interval estimation.
    """
    resolved_dir = resolve_project_path(models_dir, "models")
    context: dict[str, Any] = {
        "q_low": None,
        "q_high": None,
        "conformal_margin": 0.0,
        "half_widths": {},
    }

    q_low_path = resolved_dir / "quantile_low.pkl"
    q_high_path = resolved_dir / "quantile_high.pkl"
    q_cal_path = resolved_dir / "quantile_calibration.json"

    if q_low_path.is_file() and q_high_path.is_file():
        context["q_low"] = joblib.load(q_low_path)
        context["q_high"] = joblib.load(q_high_path)
    if q_cal_path.is_file():
        with q_cal_path.open("r", encoding="utf-8") as f:
            context["conformal_margin"] = float(json.load(f).get("conformal_margin", 0.0))

    all_metrics_path = resolved_dir / "all_metrics.json"
    if all_metrics_path.is_file():
        with all_metrics_path.open("r", encoding="utf-8") as f:
            for item in json.load(f):
                if "interval_half_width_80" in item:
                    context["half_widths"][item["name"]] = float(item["interval_half_width_80"])

    return context


def list_available_models(models_dir: str | Path = "models") -> list[dict[str, Any]]:
    """Enumerate all installed model artifacts and their metadata."""
    resolved_dir = resolve_project_path(models_dir, "models")
    available: list[dict[str, Any]] = []

    best_target = _resolve_best_target(resolved_dir)
    if best_target.is_file():
        available.append(
            {
                "id": "best",
                "name": "Best Model",
                "filename": best_target.name,
                "is_ensemble": False,
                "path": str(best_target),
            }
        )

    for idx, name in MODEL_NAMES.items():
        fname = f"model_{idx}.pkl"
        fpath = resolved_dir / fname
        if fpath.is_file():
            available.append(
                {
                    "id": idx,
                    "name": name,
                    "filename": fname,
                    "is_ensemble": idx in (3, 4, 6, 7),
                    "path": str(fpath),
                }
            )

    return available


# ─────────────────────────────────────────────────────────────────────────────
# Encoding Utilities
# ─────────────────────────────────────────────────────────────────────────────
def safe_encode(encoder: LabelEncoder, values: Any) -> np.ndarray:
    """
    Encode an iterable of categorical labels with zero-crash out-of-vocabulary fallback.
    Unseen categories map to the encoder's default class index (0).
    """
    known = set(encoder.classes_)
    result: list[int] = []
    for val in values:
        if val is None or pd.isna(val):
            s_val = "Unknown"
        else:
            s_val = str(val).strip()

        if s_val in known:
            result.append(int(encoder.transform([s_val])[0]))
        else:
            logger.debug("Unseen category '%s' mapped to fallback class 0", s_val)
            result.append(0)

    return np.array(result, dtype=int)


def _prepare_single_features(
    le_model: LabelEncoder,
    le_city: LabelEncoder,
    model_name: str,
    city_name: str,
    price: float,
    year: int,
    marketing_spend: float,
    showroom_visitors: int,
    test_drives: int,
) -> pd.DataFrame:
    """Build sanitized single-row DataFrame aligned to ``FEATURE_COLUMNS``."""
    sanitized_price = max(0.0, float(price))
    sanitized_year = max(1990, min(2050, int(year)))
    sanitized_marketing = max(0.0, float(marketing_spend))
    sanitized_visitors = max(0, int(showroom_visitors))
    sanitized_bookings = max(0, int(test_drives))

    model_enc = int(safe_encode(le_model, [model_name])[0])
    city_enc = int(safe_encode(le_city, [city_name])[0])

    return pd.DataFrame(
        [
            {
                "Model": model_enc,
                "City": city_enc,
                "Price": sanitized_price,
                "Year": sanitized_year,
                "Marketing_Spend": sanitized_marketing,
                "Showroom_Visitors": sanitized_visitors,
                "Test_Drive_Bookings": sanitized_bookings,
            }
        ]
    )[FEATURE_COLUMNS]


# ─────────────────────────────────────────────────────────────────────────────
# Single Inference & Prediction Intervals
# ─────────────────────────────────────────────────────────────────────────────
def predict_single(
    model: Any,
    le_model: LabelEncoder,
    le_city: LabelEncoder,
    model_name: str,
    city_name: str,
    price: float,
    year: int,
    marketing_spend: float,
    showroom_visitors: int,
    test_drives: int,
) -> tuple[int, float]:
    """
    Run prediction for an individual vehicle and market configuration.

    Returns
    -------
    tuple[int, float]
        (clamped_integer_units, raw_model_output)
    """
    features_df = _prepare_single_features(
        le_model,
        le_city,
        model_name,
        city_name,
        price,
        year,
        marketing_spend,
        showroom_visitors,
        test_drives,
    )
    raw_prediction = float(model.predict(features_df)[0])
    clamped_units = max(0, int(round(raw_prediction)))
    return clamped_units, raw_prediction


def predict_with_interval(
    model: Any,
    le_model: LabelEncoder,
    le_city: LabelEncoder,
    model_name: str,
    city_name: str,
    price: float,
    year: int,
    marketing_spend: float,
    showroom_visitors: int,
    test_drives: int,
    interval_context: dict[str, Any] | None = None,
    active_model_name: str = "Gradient Boosting",
) -> dict[str, Any]:
    """
    Predict single-record units sold alongside an 80% prediction interval.
    Uses conformalized quantile Gradient Boosting for Gradient Boosting, and
    residual-quantile half-widths for other model architectures.
    """
    features_df = _prepare_single_features(
        le_model,
        le_city,
        model_name,
        city_name,
        price,
        year,
        marketing_spend,
        showroom_visitors,
        test_drives,
    )
    raw = float(model.predict(features_df)[0])
    units = max(0, int(round(raw)))

    ctx = interval_context or {}
    q_low_mdl = ctx.get("q_low")
    q_high_mdl = ctx.get("q_high")
    margin = float(ctx.get("conformal_margin", 0.0))
    half_widths = ctx.get("half_widths", {})

    use_quantile = (
        active_model_name == "Gradient Boosting"
        and q_low_mdl is not None
        and q_high_mdl is not None
    )

    if use_quantile:
        raw_low = float(q_low_mdl.predict(features_df)[0]) - margin
        raw_high = float(q_high_mdl.predict(features_df)[0]) + margin
        low = max(0, min(units, int(round(raw_low))))
        high = max(units, int(round(raw_high)))
        half_width = max(1, int(round((high - low) / 2.0)))
        method = "Conformalized Quantile GBR (80%)"
    else:
        hw = float(half_widths.get(active_model_name, 4.3))
        low = max(0, int(round(raw - hw)))
        high = max(units, int(round(raw + hw)))
        half_width = max(1, int(round(hw)))
        method = "Residual 80% Quantile"

    return {
        "units": units,
        "raw": raw,
        "low": low,
        "high": high,
        "half_width": half_width,
        "method": method,
    }


def explain_prediction_drivers(
    model: Any,
    le_model: LabelEncoder,
    le_city: LabelEncoder,
    model_name: str,
    city_name: str,
    price: float,
    year: int,
    marketing_spend: float,
    showroom_visitors: int,
    test_drives: int,
    reference_df: pd.DataFrame,
) -> dict[str, Any]:
    """
    Compute local feature contributions relative to historical dataset baselines
    by replacing one numeric feature at a time with its median, and produce a
    plain-English narrative explaining what drives the prediction.
    """
    features_df = _prepare_single_features(
        le_model,
        le_city,
        model_name,
        city_name,
        price,
        year,
        marketing_spend,
        showroom_visitors,
        test_drives,
    )
    base_pred = float(model.predict(features_df)[0])

    numeric_labels = {
        "Price": "Vehicle Price",
        "Marketing_Spend": "Marketing Spend",
        "Showroom_Visitors": "Showroom Visitors",
        "Test_Drive_Bookings": "Test Drive Bookings",
        "Year": "Model Year",
    }

    drivers: list[dict[str, Any]] = []
    for col, label in numeric_labels.items():
        baseline_val = float(reference_df[col].median())
        perturbed = features_df.copy()
        perturbed[col] = baseline_val
        baseline_pred = float(model.predict(perturbed)[0])
        delta = base_pred - baseline_pred
        current_val = float(features_df[col].iloc[0])
        drivers.append(
            {
                "feature": col,
                "label": label,
                "current_value": current_val,
                "median_value": baseline_val,
                "impact_units": delta,
            }
        )

    drivers.sort(key=lambda d: abs(d["impact_units"]), reverse=True)

    # Compare against model and city historical averages
    model_subset = reference_df[reference_df["Model"].astype(str) == str(model_name)]
    city_subset = reference_df[reference_df["City"].astype(str) == str(city_name)]
    model_avg = (
        float(model_subset["Units_Sold"].mean())
        if not model_subset.empty
        else float(reference_df["Units_Sold"].mean())
    )
    city_avg = (
        float(city_subset["Units_Sold"].mean())
        if not city_subset.empty
        else float(reference_df["Units_Sold"].mean())
    )
    overall_avg = float(reference_df["Units_Sold"].mean())

    bullets: list[str] = []
    for item in drivers[:3]:
        impact = item["impact_units"]
        if abs(impact) < 0.3:
            continue
        direction = "lifts" if impact > 0 else "lowers"
        rel = "above" if item["current_value"] >= item["median_value"] else "below"
        bullets.append(
            f"**{item['label']}** is {rel} the dataset median and {direction} the estimate by "
            f"**{abs(impact):.1f} units** ({impact:+.1f})."
        )

    if not bullets:
        bullets.append(
            "All numerical inputs are close to historical medians, yielding a near-baseline forecast."
        )

    return {
        "base_prediction": base_pred,
        "drivers": drivers,
        "bullets": bullets,
        "model_avg": model_avg,
        "city_avg": city_avg,
        "overall_avg": overall_avg,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Bulk Scoring
# ─────────────────────────────────────────────────────────────────────────────
def _prepare_bulk_features(
    le_model: LabelEncoder,
    le_city: LabelEncoder,
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Validate required columns and encode a batch DataFrame for scoring."""
    df_clean = normalize_feature_columns(df)
    missing_cols = [c for c in FEATURE_COLUMNS if c not in df_clean.columns]
    if missing_cols:
        raise ValueError(
            f"Dataset is missing required columns: {', '.join(missing_cols)}. "
            f"Expected schema: {', '.join(FEATURE_COLUMNS)}"
        )

    scoring_df = pd.DataFrame(index=df_clean.index)
    scoring_df["Model"] = safe_encode(le_model, df_clean["Model"])
    scoring_df["City"] = safe_encode(le_city, df_clean["City"])
    scoring_df["Price"] = (
        pd.to_numeric(df_clean["Price"], errors="coerce").fillna(0.0).clip(lower=0.0)
    )
    scoring_df["Year"] = pd.to_numeric(df_clean["Year"], errors="coerce").fillna(2025).astype(int)
    scoring_df["Marketing_Spend"] = (
        pd.to_numeric(df_clean["Marketing_Spend"], errors="coerce").fillna(0.0).clip(lower=0.0)
    )
    scoring_df["Showroom_Visitors"] = (
        pd.to_numeric(df_clean["Showroom_Visitors"], errors="coerce")
        .fillna(0)
        .clip(lower=0)
        .astype(int)
    )
    scoring_df["Test_Drive_Bookings"] = (
        pd.to_numeric(df_clean["Test_Drive_Bookings"], errors="coerce")
        .fillna(0)
        .clip(lower=0)
        .astype(int)
    )
    return scoring_df[FEATURE_COLUMNS]


def predict_bulk(
    model: Any,
    le_model: LabelEncoder,
    le_city: LabelEncoder,
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Score an entire DataFrame in batch.
    Tolerates case-insensitive column headers and trailing spaces.
    """
    if df.empty:
        result = df.copy()
        result["Predicted_Units_Sold"] = pd.Series(dtype=int)
        return result

    scoring_df = _prepare_bulk_features(le_model, le_city, df)
    raw_scores = model.predict(scoring_df)

    output_df = df.copy()
    output_df["Predicted_Units_Sold"] = np.maximum(0, np.round(raw_scores)).astype(int)
    return output_df


def predict_bulk_with_intervals(
    model: Any,
    le_model: LabelEncoder,
    le_city: LabelEncoder,
    df: pd.DataFrame,
    interval_context: dict[str, Any] | None = None,
    active_model_name: str = "Gradient Boosting",
) -> pd.DataFrame:
    """
    Score a batch DataFrame and append 80% prediction interval columns:
    ``Predicted_Units_Sold``, ``Prediction_Low``, ``Prediction_High``,
    and ``Prediction_Range``.
    """
    if df.empty:
        result = df.copy()
        result["Predicted_Units_Sold"] = pd.Series(dtype=int)
        result["Prediction_Low"] = pd.Series(dtype=int)
        result["Prediction_High"] = pd.Series(dtype=int)
        result["Prediction_Range"] = pd.Series(dtype=str)
        return result

    scoring_df = _prepare_bulk_features(le_model, le_city, df)
    raw_scores = np.asarray(model.predict(scoring_df), dtype=float)
    units = np.maximum(0, np.round(raw_scores)).astype(int)

    ctx = interval_context or {}
    q_low_mdl = ctx.get("q_low")
    q_high_mdl = ctx.get("q_high")
    margin = float(ctx.get("conformal_margin", 0.0))
    half_widths = ctx.get("half_widths", {})

    use_quantile = (
        active_model_name == "Gradient Boosting"
        and q_low_mdl is not None
        and q_high_mdl is not None
    )

    if use_quantile:
        raw_low = np.asarray(q_low_mdl.predict(scoring_df), dtype=float) - margin
        raw_high = np.asarray(q_high_mdl.predict(scoring_df), dtype=float) + margin
        low = np.maximum(0, np.minimum(units, np.round(raw_low).astype(int)))
        high = np.maximum(units, np.round(raw_high).astype(int))
    else:
        hw = float(half_widths.get(active_model_name, 4.3))
        low = np.maximum(0, np.round(raw_scores - hw).astype(int))
        high = np.maximum(units, np.round(raw_scores + hw).astype(int))

    half_span = np.maximum(1, np.round((high - low) / 2.0).astype(int))

    output_df = df.copy()
    output_df["Predicted_Units_Sold"] = units
    output_df["Prediction_Low"] = low
    output_df["Prediction_High"] = high
    output_df["Prediction_Range"] = [
        f"± {int(half_span[i])} ({int(low[i])}–{int(high[i])})"
        for i in range(len(units))
    ]
    return output_df


def predict_future_year(
    model: Any,
    le_model: LabelEncoder,
    le_city: LabelEncoder,
    scenario_df: pd.DataFrame,
    interval_context: dict[str, Any] | None = None,
    active_model_name: str = "Gradient Boosting",
) -> pd.DataFrame:
    """Score a future multi-scenario projection dataset with optional intervals."""
    if interval_context is not None:
        return predict_bulk_with_intervals(
            model,
            le_model,
            le_city,
            scenario_df,
            interval_context=interval_context,
            active_model_name=active_model_name,
        )
    return predict_bulk(model, le_model, le_city, scenario_df)
