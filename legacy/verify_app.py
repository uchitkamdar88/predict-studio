import sys

sys.path.insert(0, ".")

from src.data_processing import build_future_scenario, load_data  # noqa: E402
from src.model import get_model_and_encoders  # noqa: E402
from src.prediction import load_model, predict_future_year, predict_single  # noqa: E402

print("=== Loading data...")
df = load_data('data/bmw_sales_data.csv')
print(f"Rows: {len(df)}")

print("=== Loading model...")
m, le_m, le_c, metrics, yt, yp, all_res, best_name = get_model_and_encoders()
print(f"Loaded: {best_name} (Total registered models in comparison: {len(all_res)})")
print("Metrics:", metrics)

print("=== Single prediction with Best Model...")
u, r = predict_single(m, le_m, le_c, '5 Series', 'Mumbai', 6500000, 2024, 500000, 200, 40)
print(f"2024 prediction ({best_name}): {u} units (raw: {r:.2f})")

# Test Bagging and AdaBoost model loading
bagging_mdl = load_model(6)
u_bag, r_bag = predict_single(bagging_mdl, le_m, le_c, '5 Series', 'Mumbai', 6500000, 2024, 500000, 200, 40)
print(f"2024 prediction (Model 6 - Bagging): {u_bag} units (raw: {r_bag:.2f})")

adaboost_mdl = load_model(7)
u_ada, r_ada = predict_single(adaboost_mdl, le_m, le_c, '5 Series', 'Mumbai', 6500000, 2024, 500000, 200, 40)
print(f"2024 prediction (Model 7 - AdaBoost): {u_ada} units (raw: {r_ada:.2f})")

print("=== Single prediction (future year)...")
u2, r2 = predict_single(m, le_m, le_c, '5 Series', 'Mumbai', 7000000, 2028, 600000, 230, 50)
print(f"2028 prediction: {u2} units (raw: {r2:.2f})")

print("=== Building future scenario 2026...")
growth = {'price_growth': 5, 'marketing_growth': 8, 'visitor_growth': 3, 'booking_growth': 4}
scenario = build_future_scenario(df, 2026, growth)
print(f"Scenario rows: {len(scenario)}, columns: {list(scenario.columns)}")

print("=== Predicting future scenario...")
res = predict_future_year(m, le_m, le_c, scenario)
total = res["Predicted_Units_Sold"].sum()
top_model = res.groupby("Model")["Predicted_Units_Sold"].sum().idxmax()
top_city = res.groupby("City")["Predicted_Units_Sold"].sum().idxmax()
print(f"Total predicted units 2026: {total:,}")
print(f"Top model: {top_model}")
print(f"Top city: {top_city}")
print()
print("=== ALL TESTS PASSED ===")
