"""
tests/test_models.py
Verification tests ensuring all 7 serialized regression and ensemble models load
and execute predictions without error.
"""

import os

import pytest

from src.model import get_model_and_encoders, load_evaluation_artifacts
from src.prediction import MODEL_NAMES, load_model, predict_single


@pytest.fixture(scope="module")
def encoders():
    _, le_m, le_c, _, _, _, _, _ = get_model_and_encoders()
    return le_m, le_c


@pytest.mark.parametrize("model_idx", [1, 2, 3, 4, 5, 6, 7])
def test_all_numbered_models_load_and_predict(model_idx, encoders):
    le_m, le_c = encoders
    model_name = MODEL_NAMES[model_idx]

    # Verify loading by int identifier
    model = load_model(model_idx, models_dir="models")
    assert model is not None, f"Model {model_idx} ({model_name}) could not be loaded."

    # Verify prediction with each model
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


def test_best_model_loads_and_predicts(encoders):
    le_m, le_c = encoders
    best_model = load_model("best", models_dir="models")
    assert best_model is not None

    units, raw = predict_single(
        best_model, le_m, le_c,
        model_name="3 Series",
        city_name="Delhi",
        price=4500000.0,
        year=2024,
        marketing_spend=600000.0,
        showroom_visitors=350,
        test_drives=75,
    )
    assert isinstance(units, int)
    assert units >= 0


def test_invalid_model_identifier_raises():
    with pytest.raises(FileNotFoundError):
        load_model(99, models_dir="models")


def test_missing_artifacts_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        get_model_and_encoders(models_dir=tmp_path, auto_train=False)


def test_model_artifacts_under_size_budget():
    models_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
    max_file_bytes = 25 * 1024 * 1024
    total_bytes = 0
    for fname in os.listdir(models_dir):
        fpath = os.path.join(models_dir, fname)
        if os.path.isfile(fpath):
            sz = os.path.getsize(fpath)
            total_bytes += sz
            assert sz < max_file_bytes, f"{fname} exceeds 25 MB ({sz} bytes)"
    assert total_bytes < 30 * 1024 * 1024


def test_phase2_evaluation_artifacts_present_and_valid():
    artifacts = load_evaluation_artifacts(models_dir="models")
    temporal = artifacts["temporal_metrics"]
    fi = artifacts["feature_importance"]
    q_cal = artifacts["quantile_calibration"]

    assert temporal.get("test_year") == 2025
    assert len(temporal.get("models", [])) == 7
    gb_temp = next(m for m in temporal["models"] if m["name"] == "Gradient Boosting")
    assert gb_temp["R2"] > 0.90

    perm = fi.get("permutation_importance", [])
    assert len(perm) == 7
    assert perm[0]["importance_mean"] > 0

    assert 0.70 <= q_cal.get("empirical_test_coverage", 0.0) <= 0.95


