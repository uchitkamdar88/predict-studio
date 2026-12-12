"""
tests/test_data_processing.py
Unit tests for data loading, cleaning, preprocessing, and scenario generation.
"""

import numpy as np
import pandas as pd
import pytest

from src.data_processing import (
    build_future_scenario,
    clean_dataset,
    get_dataset_summary,
    load_data,
    preprocess_for_training,
    validate_bulk_dataframe,
)


def test_load_data_valid(tmp_path):
    csv_file = tmp_path / "valid.csv"
    csv_file.write_text("Model,City,Price\n3 Series,Delhi,4500000\n", encoding="utf-8")
    df = load_data(str(csv_file))
    assert not df.empty
    assert list(df.columns) == ["Model", "City", "Price"]
    assert df.iloc[0]["Model"] == "3 Series"


def test_load_data_strips_whitespace_headers(tmp_path):
    csv_file = tmp_path / "whitespace.csv"
    csv_file.write_text(" Model , City , Price \n3 Series,Delhi,4500000\n", encoding="utf-8")
    df = load_data(str(csv_file))
    assert list(df.columns) == ["Model", "City", "Price"]


def test_load_data_empty_raises(tmp_path):
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        load_data(str(empty_csv))


def test_clean_dataset_imputes_missing_and_removes_duplicates():
    raw_data = pd.DataFrame({
        "Model": ["3 Series", None, "3 Series", "3 Series"],
        "City": ["Delhi", "Mumbai", "Delhi", "Delhi"],
        "Price": [4500000.0, np.nan, 4500000.0, 4500000.0],
        "Year": [2024, 2024, 2024, 2024],
        "Marketing_Spend": [500000.0, 500000.0, 500000.0, 500000.0],
        "Showroom_Visitors": [200, 200, 200, 200],
        "Test_Drive_Bookings": [40, 40, 40, 40],
        "Units_Sold": [30, 25, 30, 30],
    })
    cleaned, stats = clean_dataset(raw_data)
    assert cleaned.isnull().sum().sum() == 0
    assert stats["duplicates_removed"] >= 2
    assert len(cleaned) == 2


def test_clean_dataset_empty():
    empty_df = pd.DataFrame()
    cleaned, stats = clean_dataset(empty_df)
    assert cleaned.empty
    assert stats["rows_before"] == 0


def test_get_dataset_summary():
    df = pd.DataFrame({
        "Model": ["3 Series", "5 Series"],
        "Price": [4500000, 6500000],
        "Year": [2023, 2024],
    })
    summary = get_dataset_summary(df)
    assert summary["n_rows"] == 2
    assert summary["n_cols"] == 3
    assert summary["year_range"] == (2023, 2024)


def test_preprocess_for_training():
    df = pd.DataFrame({
        "Record_ID": [1, 2],
        "Model": ["3 Series", "5 Series"],
        "City": ["Delhi", "Mumbai"],
        "Price": [4500000, 6500000],
        "Year": [2023, 2024],
        "Marketing_Spend": [500000, 600000],
        "Showroom_Visitors": [200, 250],
        "Test_Drive_Bookings": [40, 50],
        "Units_Sold": [25, 30],
    })
    proc, le_m, le_c = preprocess_for_training(df)
    assert "Record_ID" not in proc.columns
    assert np.issubdtype(proc["Model"].dtype, np.integer)
    assert np.issubdtype(proc["City"].dtype, np.integer)


def test_build_future_scenario():
    base_df = pd.DataFrame({
        "Model": ["3 Series", "5 Series"],
        "City": ["Delhi", "Mumbai"],
        "Price": [5000000.0, 7000000.0],
        "Year": [2024, 2024],
        "Marketing_Spend": [500000.0, 600000.0],
        "Showroom_Visitors": [200, 250],
        "Test_Drive_Bookings": [40, 50],
        "Units_Sold": [30, 35],
    })
    scenario = build_future_scenario(base_df, future_year=2026)
    assert not scenario.empty
    assert (scenario["Year"] == 2026).all()
    # Prices should have grown
    assert (scenario["Price"] > 5000000.0).any()


def test_build_future_scenario_past_year_raises():
    base_df = pd.DataFrame({
        "Model": ["3 Series"],
        "City": ["Delhi"],
        "Price": [5000000.0],
        "Year": [2024],
        "Marketing_Spend": [500000.0],
        "Showroom_Visitors": [200],
        "Test_Drive_Bookings": [40],
    })
    with pytest.raises(ValueError):
        build_future_scenario(base_df, future_year=2023)


def test_validate_bulk_dataframe_valid():
    df = pd.DataFrame([
        {
            " model ": "3 Series",
            "CITY": "Delhi",
            "Price": 4500000,
            "Year": 2024,
            "Marketing_Spend": 500000,
            "Showroom_Visitors": 200,
            "Test_Drive_Bookings": 40,
        }
    ])
    normalized, errors = validate_bulk_dataframe(df)
    assert errors == []
    assert "Model" in normalized.columns
    assert "City" in normalized.columns


def test_validate_bulk_dataframe_row_level_errors():
    df = pd.DataFrame([
        {
            "Model": "",
            "City": "Delhi",
            "Price": -100,
            "Year": 2024,
            "Marketing_Spend": 500000,
            "Showroom_Visitors": "bad_num",
            "Test_Drive_Bookings": 40,
        }
    ])
    _, errors = validate_bulk_dataframe(df)
    cols = {e["column"] for e in errors}
    assert {"Model", "Price", "Showroom_Visitors"}.issubset(cols)
    assert all(e["row"] == 1 for e in errors)


def test_validate_bulk_dataframe_missing_columns():
    df = pd.DataFrame([{"Model": "3 Series", "City": "Delhi"}])
    _, errors = validate_bulk_dataframe(df)
    assert len(errors) == 5
    assert all(e["row"] == 0 for e in errors)

