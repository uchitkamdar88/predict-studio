"""
tests/test_prediction.py
Unit tests for single prediction, bulk scoring, encoders, and boundary handling.
"""

import pandas as pd
import pytest
from sklearn.preprocessing import LabelEncoder

from src.data_processing import FORECAST_SCENARIOS, build_future_scenario, load_data
from src.model import get_model_and_encoders
from src.prediction import (
    explain_prediction_drivers,
    list_available_models,
    load_interval_context,
    load_model,
    predict_bulk,
    predict_bulk_with_intervals,
    predict_future_year,
    predict_single,
    predict_with_interval,
    safe_encode,
)


@pytest.fixture(scope="module")
def model_context():
    model, le_m, le_c, metrics, yt, yp, all_res, best_name = get_model_and_encoders()
    return {
        "model": model,
        "le_model": le_m,
        "le_city": le_c,
        "best_name": best_name,
    }


def test_safe_encode_known_and_unseen():
    le = LabelEncoder()
    le.fit(["BMW 3 Series", "BMW 5 Series", "BMW X5"])

    # Known values
    encoded = safe_encode(le, ["BMW 3 Series", "BMW X5"])
    assert len(encoded) == 2
    assert encoded[0] == 0
    assert encoded[1] == 2

    # Unseen value should gracefully fallback to index 0 without raising KeyError
    encoded_unseen = safe_encode(le, ["Unknown Concept Car", None])
    assert len(encoded_unseen) == 2
    assert encoded_unseen[0] == 0
    assert encoded_unseen[1] == 0


def test_predict_single_normal(model_context):
    model = model_context["model"]
    le_m = model_context["le_model"]
    le_c = model_context["le_city"]

    units, raw = predict_single(
        model, le_m, le_c,
        model_name="5 Series",
        city_name="Mumbai",
        price=6500000.0,
        year=2024,
        marketing_spend=500000.0,
        showroom_visitors=200,
        test_drives=40,
    )
    assert isinstance(units, int)
    assert units >= 0
    assert isinstance(raw, float)


def test_predict_single_boundary_inputs(model_context):
    model = model_context["model"]
    le_m = model_context["le_model"]
    le_c = model_context["le_city"]

    # Zero showroom visitors and zero test drives
    units, raw = predict_single(
        model, le_m, le_c,
        model_name="3 Series",
        city_name="Delhi",
        price=3500000.0,
        year=2024,
        marketing_spend=0.0,
        showroom_visitors=0,
        test_drives=0,
    )
    assert units >= 0

    # Negative inputs should be defensively clamped and never crash
    units_neg, raw_neg = predict_single(
        model, le_m, le_c,
        model_name="3 Series",
        city_name="Delhi",
        price=-1000.0,
        year=2024,
        marketing_spend=-500.0,
        showroom_visitors=-10,
        test_drives=-5,
    )
    assert units_neg >= 0


def test_predict_bulk_valid(model_context):
    model = model_context["model"]
    le_m = model_context["le_model"]
    le_c = model_context["le_city"]

    batch_df = pd.DataFrame([
        {
            "Model": "3 Series",
            "City": "Delhi",
            "Price": 4500000,
            "Year": 2024,
            "Marketing_Spend": 500000,
            "Showroom_Visitors": 200,
            "Test_Drive_Bookings": 40,
        },
        {
            "Model": "X5",
            "City": "Bengaluru",
            "Price": 9500000,
            "Year": 2024,
            "Marketing_Spend": 800000,
            "Showroom_Visitors": 300,
            "Test_Drive_Bookings": 60,
        },
    ])

    results = predict_bulk(model, le_m, le_c, batch_df)
    assert "Predicted_Units_Sold" in results.columns
    assert len(results) == 2
    assert (results["Predicted_Units_Sold"] >= 0).all()


def test_predict_bulk_case_insensitive_and_whitespace(model_context):
    model = model_context["model"]
    le_m = model_context["le_model"]
    le_c = model_context["le_city"]

    # Lowercase & whitespace-padded headers
    batch_df = pd.DataFrame([
        {
            " model ": "3 Series",
            " city ": "Delhi",
            " price ": 4500000,
            " year ": 2024,
            " marketing_spend ": 500000,
            " showroom_visitors ": 200,
            " test_drive_bookings ": 40,
        }
    ])

    results = predict_bulk(model, le_m, le_c, batch_df)
    assert "Predicted_Units_Sold" in results.columns
    assert len(results) == 1


def test_predict_bulk_missing_columns_raises(model_context):
    model = model_context["model"]
    le_m = model_context["le_model"]
    le_c = model_context["le_city"]

    incomplete_df = pd.DataFrame([
        {"Model": "3 Series", "Price": 4500000}
    ])
    with pytest.raises(ValueError) as excinfo:
        predict_bulk(model, le_m, le_c, incomplete_df)
    assert "missing required columns" in str(excinfo.value).lower()


def test_list_available_models():
    models = list_available_models()
    assert len(models) >= 7
    ids = [m["id"] for m in models]
    assert "best" in ids
    for i in range(1, 8):
        assert i in ids


def test_predict_single_and_bulk_unseen_categories(model_context):
    model = model_context["model"]
    le_m = model_context["le_model"]
    le_c = model_context["le_city"]

    units, raw = predict_single(
        model,
        le_m,
        le_c,
        model_name="Future Concept X99",
        city_name="Atlantis",
        price=7500000.0,
        year=2025,
        marketing_spend=600000.0,
        showroom_visitors=220,
        test_drives=45,
    )
    assert isinstance(units, int)
    assert units >= 0
    assert isinstance(raw, float)

    df_unseen = pd.DataFrame([
        {
            "Model": "Future Concept X99",
            "City": "Atlantis",
            "Price": 7500000.0,
            "Year": 2025,
            "Marketing_Spend": 600000.0,
            "Showroom_Visitors": 220,
            "Test_Drive_Bookings": 45,
        }
    ])
    res = predict_bulk(model, le_m, le_c, df_unseen)
    assert res["Predicted_Units_Sold"].iloc[0] == units


def test_predict_future_year_forecast_pipeline(model_context):
    model = model_context["model"]
    le_m = model_context["le_model"]
    le_c = model_context["le_city"]

    base_df = pd.DataFrame([
        {
            "Model": "3 Series",
            "City": "Delhi",
            "Price": 4500000.0,
            "Year": 2025,
            "Marketing_Spend": 600000.0,
            "Showroom_Visitors": 300,
            "Test_Drive_Bookings": 60,
            "Units_Sold": 32,
        },
        {
            "Model": "X5",
            "City": "Mumbai",
            "Price": 9500000.0,
            "Year": 2025,
            "Marketing_Spend": 900000.0,
            "Showroom_Visitors": 250,
            "Test_Drive_Bookings": 50,
            "Units_Sold": 24,
        },
    ])
    scenario = build_future_scenario(
        base_df,
        future_year=2028,
        growth_rates={
            "price_growth": 4.0,
            "marketing_growth": 6.0,
            "visitor_growth": 3.0,
            "booking_growth": 3.5,
        },
    )
    forecast = predict_future_year(model, le_m, le_c, scenario)
    assert len(forecast) == 4  # 2 models x 2 cities
    assert (forecast["Year"] == 2028).all()
    assert (forecast["Predicted_Units_Sold"] >= 0).all()


def test_predict_with_interval_and_drivers(model_context):
    model = model_context["model"]
    le_m = model_context["le_model"]
    le_c = model_context["le_city"]
    ctx = load_interval_context("models")
    df_ref = load_data("data/bmw_sales_data.csv")

    res_gb = predict_with_interval(
        model,
        le_m,
        le_c,
        "3 Series",
        "Delhi",
        4500000.0,
        2024,
        600000.0,
        350,
        75,
        interval_context=ctx,
        active_model_name="Gradient Boosting",
    )
    assert res_gb["low"] <= res_gb["units"] <= res_gb["high"]
    assert res_gb["half_width"] >= 1
    assert "Quantile" in res_gb["method"]

    ridge = load_model(2, models_dir="models")
    res_ridge = predict_with_interval(
        ridge,
        le_m,
        le_c,
        "3 Series",
        "Delhi",
        4500000.0,
        2024,
        600000.0,
        350,
        75,
        interval_context=ctx,
        active_model_name="Ridge",
    )
    assert res_ridge["low"] <= res_ridge["units"] <= res_ridge["high"]
    assert "Residual" in res_ridge["method"]

    exp = explain_prediction_drivers(
        model,
        le_m,
        le_c,
        "3 Series",
        "Delhi",
        4500000.0,
        2024,
        600000.0,
        350,
        75,
        reference_df=df_ref,
    )
    assert len(exp["drivers"]) == 5
    assert len(exp["bullets"]) >= 1


def test_predict_bulk_and_scenarios_with_intervals(model_context):
    model = model_context["model"]
    le_m = model_context["le_model"]
    le_c = model_context["le_city"]
    ctx = load_interval_context("models")
    df_ref = load_data("data/bmw_sales_data.csv").head(50)

    cons = predict_future_year(
        model,
        le_m,
        le_c,
        build_future_scenario(df_ref, 2027, FORECAST_SCENARIOS["Conservative"]),
        interval_context=ctx,
        active_model_name="Gradient Boosting",
    )
    opt = predict_future_year(
        model,
        le_m,
        le_c,
        build_future_scenario(df_ref, 2027, FORECAST_SCENARIOS["Optimistic"]),
        interval_context=ctx,
        active_model_name="Gradient Boosting",
    )
    for frame in (cons, opt):
        assert {"Predicted_Units_Sold", "Prediction_Low", "Prediction_High", "Prediction_Range"}.issubset(
            frame.columns
        )
        assert (frame["Prediction_Low"] <= frame["Predicted_Units_Sold"]).all()
        assert (frame["Predicted_Units_Sold"] <= frame["Prediction_High"]).all()

    assert opt["Predicted_Units_Sold"].sum() >= cons["Predicted_Units_Sold"].sum()

    bulk_in = df_ref[["Model", "City", "Price", "Year", "Marketing_Spend", "Showroom_Visitors", "Test_Drive_Bookings"]].head(5)
    bulk_out = predict_bulk_with_intervals(model, le_m, le_c, bulk_in, interval_context=ctx)
    assert len(bulk_out) == 5
    assert "Prediction_Range" in bulk_out.columns


