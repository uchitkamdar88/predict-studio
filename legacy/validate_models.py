"""
validate_models.py
==================
Trains all 7 models, verifies pkl files, loads each and runs a sample
prediction through every model.  Run from the project root:

    python validate_models.py
"""
import os
import sys

import joblib

# ── Add project root to path ──────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.model import train_model
from src.prediction import predict_single

MODELS_DIR = "models"
DATA_PATH  = "data/bmw_sales_data.csv"
if not os.path.exists(DATA_PATH):
    DATA_PATH = "bmw_sales_data.csv"

MODEL_NAMES = [
    "Linear Regression",
    "Ridge",
    "Random Forest",
    "Gradient Boosting",
    "SVR",
    "Bagging",
    "AdaBoost",
]

# ── Step 1: Train all 7 models ────────────────────────────────────────────────
print("=" * 65)
print("  TRAINING ALL 7 MODELS")
print("=" * 65)
(
    best_model, le_model, le_city,
    best_metrics, y_test, y_pred_best,
    all_results, best_model_name,
) = train_model(data_path=DATA_PATH, models_dir=MODELS_DIR)

# ── Step 2: Verify all pkl files exist ───────────────────────────────────────
print("\n" + "=" * 65)
print("  PKL FILE VERIFICATION")
print("=" * 65)
expected_files = [
    "best_model_name.json",
    "all_metrics.json",
    "metrics.json",
    "label_encoder_model.pkl",
    "label_encoder_city.pkl",
    *(f"model_{i}.pkl" for i in range(1, 8)),
]
all_ok = True
for fname in expected_files:
    fpath = os.path.join(MODELS_DIR, fname)
    exists = os.path.exists(fpath)
    size   = os.path.getsize(fpath) if exists else 0
    status = "OK" if (exists and size > 0) else "MISSING"
    print(f"  {status}  {fpath}  ({size:,} bytes)")
    if not (exists and size > 0):
        all_ok = False

# ── Step 3: Load each numbered pkl and run a sample prediction ────────────────
print("\n" + "=" * 65)
print("  SAMPLE PREDICTION THROUGH EVERY MODEL")
print("=" * 65)
le_model_obj = joblib.load(os.path.join(MODELS_DIR, "label_encoder_model.pkl"))
le_city_obj  = joblib.load(os.path.join(MODELS_DIR, "label_encoder_city.pkl"))

# Use valid known categories
sample_model_name = le_model_obj.classes_[0]
sample_city_name  = le_city_obj.classes_[0]

print(f"  Sample input: Model={sample_model_name}, City={sample_city_name}, "
      f"Price=50000, Year=2024, Marketing=500000, Visitors=1000, TestDrives=100\n")

pred_errors = []
for i, name in enumerate(MODEL_NAMES, start=1):
    pkl_path = os.path.join(MODELS_DIR, f"model_{i}.pkl")
    try:
        loaded = joblib.load(pkl_path)
        units, raw = predict_single(
            loaded, le_model_obj, le_city_obj,
            model_name=sample_model_name,
            city_name=sample_city_name,
            price=50000,
            year=2024,
            marketing_spend=500000,
            showroom_visitors=1000,
            test_drives=100,
        )
        print(f"  model_{i}.pkl  [{name:>20}]  ->  Predicted Units Sold = {units}  (raw={raw:.4f})")
    except Exception as exc:
        print(f"  model_{i}.pkl  [{name:>20}]  ERROR: {exc}")
        pred_errors.append((i, name, str(exc)))

# ── Step 4: Print evaluation summary ─────────────────────────────────────────
print("\n" + "=" * 65)
print("  ALL-MODEL EVALUATION SUMMARY (Test set)")
print("=" * 65)
print(f"  {'#':<3} {'Model':<22} {'CV R2':>8} {'Test R2':>9} {'MAE':>10} {'RMSE':>10}")
print("  " + "-" * 63)
for i, r in enumerate(all_results, start=1):
    print(
        f"  {i:<3} {r['name']:<22} "
        f"{r['cv_r2_mean']:>8.4f} "
        f"{r['R2']:>9.4f} "
        f"{r['MAE']:>10.4f} "
        f"{r['RMSE']:>10.4f}"
    )
print(f"\n  Best model: {best_model_name}")
print(f"     MAE={best_metrics['MAE']:.4f}  RMSE={best_metrics['RMSE']:.4f}  R2={best_metrics['R2']:.4f}")

# ── Final status ──────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
if all_ok and not pred_errors:
    print("  ALL VALIDATIONS PASSED -- 7 models trained, saved, loaded & predicted.")
else:
    if not all_ok:
        print("  Some pkl files are missing or empty!")
    for e in pred_errors:
        print(f"  model_{e[0]} ({e[1]}) prediction failed: {e[2]}")
print("=" * 65)
