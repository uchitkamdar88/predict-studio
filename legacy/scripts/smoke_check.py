"""
scripts/smoke_check.py
======================
Production health and smoke verification script.
Validates artifact presence/sizes, end-to-end ML inference, all 8 Streamlit
pages via AppTest, and peak RSS memory budget (< 800 MB).

Run from the project root:
    python scripts/smoke_check.py
"""

from __future__ import annotations

import resource
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

from src.data_processing import (  # noqa: E402
    FORECAST_SCENARIOS,
    build_future_scenario,
    load_data,
    validate_bulk_dataframe,
)
from src.model import get_model_and_encoders, load_evaluation_artifacts  # noqa: E402
from src.paths import get_default_data_path, get_default_models_dir  # noqa: E402
from src.prediction import (  # noqa: E402
    load_interval_context,
    predict_bulk_with_intervals,
    predict_future_year,
    predict_with_interval,
)


def _rss_mb() -> float:
    """Return peak RSS memory in MB (macOS returns bytes, Linux returns KB)."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return usage / (1024 * 1024)
    return usage / 1024.0


def main() -> None:
    """Execute end-to-end health and smoke checks."""
    t_start = time.time()
    data_path = get_default_data_path()
    models_dir = get_default_models_dir()

    print(f"[1/5] Checking artifact sizes in {models_dir}...")
    max_file_mb = 25.0
    total_bytes = 0
    for fpath in sorted(models_dir.iterdir()):
        if fpath.is_file():
            sz = fpath.stat().st_size
            total_bytes += sz
            assert sz < max_file_mb * 1024 * 1024, f"{fpath.name} exceeds 25 MB"
    print(f"      OK — models dir size: {total_bytes / (1024 * 1024):.2f} MB")

    print("[2/5] Loading data, models, intervals, and diagnostics...")
    df = load_data(data_path)
    model, le_m, le_c, metrics, _, _, all_res, best_name = get_model_and_encoders(
        models_dir=models_dir, data_path=data_path, auto_train=False
    )
    interval_ctx = load_interval_context(models_dir=models_dir)
    eval_artifacts = load_evaluation_artifacts(models_dir=models_dir)
    assert len(all_res) == 7
    assert eval_artifacts["temporal_metrics"].get("test_year") == 2025
    print(f"      OK — Best model: {best_name} (R2={metrics['R2']:.4f})")

    print("[3/5] Running single, bulk, and 2026 forecast inference...")
    single = predict_with_interval(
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
        interval_context=interval_ctx,
        active_model_name=best_name,
    )
    assert single["low"] <= single["units"] <= single["high"]

    sample_in = df[
        ["Model", "City", "Price", "Year", "Marketing_Spend", "Showroom_Visitors", "Test_Drive_Bookings"]
    ].head(10)
    norm_df, errs = validate_bulk_dataframe(sample_in)
    assert errs == []
    bulk_out = predict_bulk_with_intervals(model, le_m, le_c, norm_df, interval_context=interval_ctx)
    assert len(bulk_out) == 10

    scen = build_future_scenario(df, 2026, FORECAST_SCENARIOS["Base"])
    fut = predict_future_year(model, le_m, le_c, scen, interval_context=interval_ctx)
    assert len(fut) == 500
    print(f"      OK — Single: {single['units']} ± {single['half_width']} | 2026 sum: {fut['Predicted_Units_Sold'].sum():,}")

    print("[4/5] Rendering all 8 Streamlit pages via AppTest...")
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception and not at.error

    nav_pages = [
        ("nav_group_0", "Dashboard"),
        ("nav_group_0", "Dataset & Upload"),
        ("nav_group_0", "Data Cleaning"),
        ("nav_group_1", "Model Performance"),
        ("nav_group_1", "Sales Prediction"),
        ("nav_group_1", "Bulk Prediction"),
        ("nav_group_1", "Future Year Forecast"),
        ("nav_group_2", "About Data & Limits"),
    ]
    for group_key, page_name in nav_pages:
        for radio in at.sidebar.radio:
            if radio.key == group_key:
                radio.set_value(page_name).run()
                break
        assert not at.exception, f"Exception on {page_name}: {at.exception}"
        assert not at.error, f"Error on {page_name}: {at.error}"
    print("      OK — All 8 pages rendered cleanly")

    rss = _rss_mb()
    print(f"[5/5] Peak RSS memory: {rss:.1f} MB (limit < 800 MB) | Elapsed: {time.time() - t_start:.2f}s")
    assert rss < 800.0, f"Peak RSS memory {rss:.1f} MB exceeded 800 MB budget!"
    print("SMOKE CHECK PASSED")


if __name__ == "__main__":
    main()
