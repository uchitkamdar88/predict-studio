"""
src/data_processing.py
======================
Production data loading, cleaning, validation, and scenario engineering
for the BMW Sales Prediction System.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Canonical Column Definitions
# ─────────────────────────────────────────────────────────────────────────────
FEATURE_COLUMNS: list[str] = [
    "Model",
    "City",
    "Price",
    "Year",
    "Marketing_Spend",
    "Showroom_Visitors",
    "Test_Drive_Bookings",
]

TARGET_COLUMN: str = "Units_Sold"

CATEGORICAL_COLUMNS: list[str] = ["Model", "City"]

NUMERICAL_COLUMNS: list[str] = [
    "Price",
    "Year",
    "Marketing_Spend",
    "Showroom_Visitors",
    "Test_Drive_Bookings",
]

# Historical dataset year bounds & default forecast horizon
DATASET_YEAR_MIN: int = 2022
DATASET_YEAR_MAX: int = 2025
FORECAST_YEAR_MIN: int = DATASET_YEAR_MAX + 1
FORECAST_YEAR_MAX: int = 2030

FORECAST_SCENARIOS: dict[str, dict[str, float]] = {
    "Conservative": {
        "price_growth": 4.0,
        "marketing_growth": 2.0,
        "visitor_growth": 1.0,
        "booking_growth": 1.5,
    },
    "Base": {
        "price_growth": 5.0,
        "marketing_growth": 8.0,
        "visitor_growth": 3.0,
        "booking_growth": 4.0,
    },
    "Optimistic": {
        "price_growth": 6.0,
        "marketing_growth": 14.0,
        "visitor_growth": 7.0,
        "booking_growth": 8.5,
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# Data Ingestion & Summary
# ─────────────────────────────────────────────────────────────────────────────
def load_data(source: Any) -> pd.DataFrame:
    """
    Load a CSV dataset from a file path string, Path object, or file-like buffer.
    Performs column whitespace stripping and validation.

    Parameters
    ----------
    source : str | Path | BinaryIO | StringIO
        Path or buffer to load.

    Returns
    -------
    pd.DataFrame
        Loaded DataFrame with stripped column headers.

    Raises
    ------
    ValueError
        If the file is empty or cannot be parsed as a valid CSV.
    """
    try:
        df = pd.read_csv(source)
    except pd.errors.EmptyDataError as err:
        logger.error("Attempted to load an empty CSV source.")
        raise ValueError("The provided CSV file contains no data.") from err
    except Exception as err:
        logger.error("Error reading CSV: %s", err)
        raise ValueError(f"Unable to read CSV data: {err}") from err

    if df.empty:
        raise ValueError("The provided CSV dataset contains 0 rows.")

    # Strip accidental whitespace in column names
    df.columns = df.columns.astype(str).str.strip()
    return df


def get_dataset_summary(df: pd.DataFrame) -> dict[str, Any]:
    """
    Generate an inspection dictionary summarizing rows, columns, data types,
    missing values, duplicates, and statistical descriptions.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.

    Returns
    -------
    dict[str, Any]
        Summary metrics dictionary.
    """
    if df.empty:
        return {
            "n_rows": 0,
            "n_cols": int(df.shape[1]),
            "columns": list(df.columns),
            "dtypes": {},
            "missing_per_col": {},
            "total_missing": 0,
            "duplicate_rows": 0,
            "describe": pd.DataFrame(),
            "year_range": None,
        }

    year_range = None
    if "Year" in df.columns:
        numeric_years = pd.to_numeric(df["Year"], errors="coerce").dropna()
        if not numeric_years.empty:
            year_range = (int(numeric_years.min()), int(numeric_years.max()))

    return {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {col: str(df[col].dtype) for col in df.columns},
        "missing_per_col": df.isnull().sum().to_dict(),
        "total_missing": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "describe": df.describe(),
        "year_range": year_range,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Data Cleaning Pipeline
# ─────────────────────────────────────────────────────────────────────────────
def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Production automated data cleaning pipeline:
      • Standardizes placeholder strings (NA, null, ?, etc.) to np.nan
      • Strips whitespace and casts numerical columns
      • Imputes missing categoricals with mode (or 'Unknown')
      • Imputes missing numericals with median (or 0.0)
      • Deduplicates exact identical rows

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, int]]
        Cleaned DataFrame and execution statistics dictionary.
    """
    if df.empty:
        return df.copy(), {
            "rows_before": 0,
            "rows_after": 0,
            "missing_before": 0,
            "missing_after": 0,
            "duplicates_removed": 0,
        }

    cleaned = df.copy()
    rows_before = int(cleaned.shape[0])
    duplicates_before = int(cleaned.duplicated().sum())

    # Replace common placeholder strings with NaN
    placeholders = ["*", "?", "NA", "N/A", "Unknown", "NULL", "null", "none", "None", "-"]
    cleaned.replace(placeholders, np.nan, inplace=True)
    cleaned.replace(r"^\s*$", np.nan, regex=True, inplace=True)

    missing_before = int(cleaned.isnull().sum().sum())

    # Cast numerical columns safely
    all_numeric = [c for c in NUMERICAL_COLUMNS if c in cleaned.columns]
    if TARGET_COLUMN in cleaned.columns:
        all_numeric.append(TARGET_COLUMN)

    for col in all_numeric:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Impute missing categoricals with mode (or 'Unknown')
    for col in CATEGORICAL_COLUMNS:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype(str).str.strip()
            # Replace string 'nan' that resulted from conversion
            cleaned[col] = cleaned[col].replace({"nan": np.nan, "": np.nan})
            if cleaned[col].isnull().sum() > 0:
                mode_vals = cleaned[col].dropna().mode()
                fallback = mode_vals.iloc[0] if not mode_vals.empty else "Unknown"
                cleaned[col] = cleaned[col].fillna(fallback)

    # Impute missing numericals with median (fallback to 0.0)
    for col in all_numeric:
        if cleaned[col].isnull().sum() > 0:
            median_val = cleaned[col].median()
            fallback = float(median_val) if not np.isnan(median_val) else 0.0
            cleaned[col] = cleaned[col].fillna(fallback)

    # Deduplicate rows
    cleaned.drop_duplicates(inplace=True)
    rows_after = int(cleaned.shape[0])
    missing_after = int(cleaned.isnull().sum().sum())

    stats = {
        "rows_before": rows_before,
        "rows_after": rows_after,
        "missing_before": missing_before,
        "missing_after": missing_after,
        "duplicates_removed": duplicates_before,
    }
    return cleaned, stats


# ─────────────────────────────────────────────────────────────────────────────
# Preprocessing for ML Training
# ─────────────────────────────────────────────────────────────────────────────
def preprocess_for_training(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, LabelEncoder, LabelEncoder]:
    """
    Prepare a cleaned DataFrame for model training:
      • Drops non-feature identifier columns (e.g. Record_ID)
      • Fits individual LabelEncoders for Model and City
      • Converts types for clean scikit-learn consumption

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned training data.

    Returns
    -------
    tuple[pd.DataFrame, LabelEncoder, LabelEncoder]
        Processed feature-ready DataFrame, Model encoder, and City encoder.
    """
    processed = df.copy()
    if "Record_ID" in processed.columns:
        processed = processed.drop(columns=["Record_ID"])

    le_model = LabelEncoder()
    le_city = LabelEncoder()

    processed["Model"] = le_model.fit_transform(processed["Model"].astype(str))
    processed["City"] = le_city.fit_transform(processed["City"].astype(str))

    return processed, le_model, le_city


# ─────────────────────────────────────────────────────────────────────────────
# Future-Year Scenario Engineering
# ─────────────────────────────────────────────────────────────────────────────
def build_future_scenario(
    base_df: pd.DataFrame,
    future_year: int,
    growth_rates: dict[str, float] | None = None,
) -> pd.DataFrame:
    """
    Generate a future scenario DataFrame by compounding growth rates against
    the most recent historical year's baseline averages.

    Parameters
    ----------
    base_df : pd.DataFrame
        Baseline historical dataset.
    future_year : int
        Target future forecast year.
    growth_rates : dict[str, float], optional
        Annual percentage growth assumptions:
          - 'price_growth'
          - 'marketing_growth'
          - 'visitor_growth'
          - 'booking_growth'

    Returns
    -------
    pd.DataFrame
        Feature-compatible scenario DataFrame ready for inference.
    """
    if growth_rates is None:
        growth_rates = {
            "price_growth": 5.0,
            "marketing_growth": 8.0,
            "visitor_growth": 3.0,
            "booking_growth": 4.0,
        }

    latest_year = int(pd.to_numeric(base_df["Year"], errors="coerce").max())
    years_ahead = future_year - latest_year
    if years_ahead <= 0:
        raise ValueError(
            f"future_year ({future_year}) must be strictly greater than latest data year ({latest_year})."
        )

    latest = base_df[base_df["Year"] == latest_year].copy()
    if latest.empty:
        raise ValueError(f"No records found for base year {latest_year}.")

    def _factor(rate_pct: float) -> float:
        clamped_rate = max(-90.0, min(500.0, float(rate_pct)))
        return (1.0 + clamped_rate / 100.0) ** years_ahead

    f_price = _factor(growth_rates.get("price_growth", 5.0))
    f_mkt = _factor(growth_rates.get("marketing_growth", 8.0))
    f_vis = _factor(growth_rates.get("visitor_growth", 3.0))
    f_bk = _factor(growth_rates.get("booking_growth", 4.0))

    value_cols = ["Price", "Marketing_Spend", "Showroom_Visitors", "Test_Drive_Bookings"]
    latest = latest.copy()
    latest["Model"] = latest["Model"].astype(str)
    latest["City"] = latest["City"].astype(str)

    pair_means = latest.groupby(["Model", "City"], as_index=True)[value_cols].mean()
    city_means = latest.groupby("City", as_index=True)[value_cols].mean()
    model_means = latest.groupby("Model", as_index=True)[value_cols].mean()
    global_means = latest[value_cols].mean()

    models = sorted(base_df["Model"].dropna().astype(str).unique())
    cities = sorted(base_df["City"].dropna().astype(str).unique())

    future_rows: list[dict[str, Any]] = []
    for model_name in models:
        for city_name in cities:
            if (model_name, city_name) in pair_means.index:
                base_vals = pair_means.loc[(model_name, city_name)]
            elif city_name in city_means.index:
                base_vals = city_means.loc[city_name]
            elif model_name in model_means.index:
                base_vals = model_means.loc[model_name]
            else:
                base_vals = global_means

            price_mean = float(base_vals["Price"]) * f_price
            mkt_mean = float(base_vals["Marketing_Spend"]) * f_mkt
            vis_mean = float(base_vals["Showroom_Visitors"]) * f_vis
            bk_mean = float(base_vals["Test_Drive_Bookings"]) * f_bk

            future_rows.append({
                "Model": model_name,
                "City": city_name,
                "Year": int(future_year),
                "Price": max(100000.0, price_mean),
                "Marketing_Spend": max(0.0, mkt_mean),
                "Showroom_Visitors": max(0, int(round(vis_mean))),
                "Test_Drive_Bookings": max(0, int(round(bk_mean))),
            })

    return pd.DataFrame(future_rows)


# ─────────────────────────────────────────────────────────────────────────────
# Bulk CSV Schema & Row-Level Validation
# ─────────────────────────────────────────────────────────────────────────────
def normalize_feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a copy of ``df`` with whitespace-stripped headers and case-insensitive
    canonical column names mapped to ``FEATURE_COLUMNS``.
    """
    normalized = df.copy()
    normalized.columns = normalized.columns.astype(str).str.strip()

    col_lookup = {col.lower(): col for col in normalized.columns}
    rename_map: dict[str, str] = {}
    for canon in FEATURE_COLUMNS:
        canon_lower = canon.lower()
        if canon not in normalized.columns and canon_lower in col_lookup:
            rename_map[col_lookup[canon_lower]] = canon

    if rename_map:
        normalized.rename(columns=rename_map, inplace=True)
    return normalized


def validate_bulk_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """
    Validate an uploaded bulk prediction DataFrame at schema and row levels.

    Checks:
      - Required feature columns are present (case-insensitive)
      - Categorical fields (Model, City) are non-empty
      - Numeric fields parse cleanly as finite numbers within sane bounds

    Returns
    -------
    tuple[pd.DataFrame, list[dict[str, Any]]]
        Normalized DataFrame and a list of row-level validation error dicts
        with keys ``row``, ``column``, ``value``, and ``issue``.
    """
    if df.empty:
        return df.copy(), [{"row": 0, "column": "ALL", "value": "", "issue": "CSV contains 0 rows."}]

    normalized = normalize_feature_columns(df)
    missing_cols = [c for c in FEATURE_COLUMNS if c not in normalized.columns]
    if missing_cols:
        return normalized, [
            {
                "row": 0,
                "column": col,
                "value": "",
                "issue": f"Missing required column '{col}'.",
            }
            for col in missing_cols
        ]

    errors: list[dict[str, Any]] = []

    for col in CATEGORICAL_COLUMNS:
        series = normalized[col]
        blank_mask = series.isna() | (series.astype(str).str.strip() == "")
        for idx in normalized.index[blank_mask]:
            errors.append(
                {
                    "row": int(idx) + 1,
                    "column": col,
                    "value": str(series.loc[idx]),
                    "issue": f"{col} must not be empty.",
                }
            )

    bounds: dict[str, tuple[float, float]] = {
        "Price": (1.0, 500_000_000.0),
        "Year": (1990.0, 2050.0),
        "Marketing_Spend": (0.0, 500_000_000.0),
        "Showroom_Visitors": (0.0, 100_000.0),
        "Test_Drive_Bookings": (0.0, 50_000.0),
    }

    for col in NUMERICAL_COLUMNS:
        parsed = pd.to_numeric(normalized[col], errors="coerce")
        min_v, max_v = bounds[col]
        invalid_mask = parsed.isna() | ~np.isfinite(parsed)
        range_mask = (~invalid_mask) & ((parsed < min_v) | (parsed > max_v))

        for idx in normalized.index[invalid_mask]:
            errors.append(
                {
                    "row": int(idx) + 1,
                    "column": col,
                    "value": str(normalized[col].loc[idx]),
                    "issue": f"{col} must be a valid finite number.",
                }
            )
        for idx in normalized.index[range_mask]:
            errors.append(
                {
                    "row": int(idx) + 1,
                    "column": col,
                    "value": str(normalized[col].loc[idx]),
                    "issue": f"{col} must be between {min_v:g} and {max_v:g}.",
                }
            )

    return normalized, errors
