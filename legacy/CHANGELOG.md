# Changelog

All notable changes to the **BMW Sales Prediction System** are documented in this file.

## [2.0.0] — 2026-12-12

### Added
- **Modular UI architecture**: Refactored monolithic `app.py` into `app.py`, `ui/theme.py`, `ui/components.py`, and 8 dedicated page modules under `ui/pages/`.
- **Time-aware sanity check**: Added 2022–2024 training -> 2025 out-of-time evaluation (`models/temporal_metrics.json`) displayed alongside random-split metrics.
- **Calibrated 80% prediction intervals**: Added conformalized quantile Gradient Boosting (`quantile_low.pkl`, `quantile_high.pkl`, 80.2% empirical test coverage) and per-model residual intervals across single, bulk, and future scenario predictions.
- **Explainability**: Added test-set permutation importance (`models/feature_importance.json`) and plain-English local feature drivers with benchmark comparisons and a gauge visualization.
- **Multi-scenario forecasting**: Locked default forecast horizon to 2026–2030, added a prominent extrapolation notice, and introduced side-by-side Conservative / Base / Optimistic scenarios.
- **About Data & Model Limits page**: Documented synthetic dataset properties, correlation vs. causation caveats, tree extrapolation boundaries, and portfolio/educational scope.
- **Interactive Dashboard filters & Bulk validation**: Added Year/City/Model filters driving all KPIs and charts with CSV export; added 10 MB upload guard and row-level schema validation in Bulk Prediction.
- **Themes & accessibility**: Added Light/Dark theme support, BMW design tokens, colourblind-safe Plotly palette, custom SVG/PNG favicon, and mobile responsiveness.
- **CI & Free Deployment**: Added GitHub Actions CI (`ruff` + `pytest`), `src/train.py`, `scripts/smoke_check.py`, `Dockerfile`, Hugging Face Spaces fallback config, `DEPLOY.md`, `CONTRIBUTING.md`, and MIT `LICENSE`.

### Changed
- Compressed all 7 serialized models (`compress=3`) and tuned Random Forest (`3.70 MB`, R² `0.9419`) & Bagging (`1.56 MB`, R² `0.9418`), bringing `models/` total size down from `215 MB` to `6.09 MB`.
- Removed duplicate `best_model.pkl` / `linear_regression_model.pkl`, `__pycache__/`, `.kilo/`, `add_ensemble_models.py`, and redundant `bmw_sales_data_preprocessed.csv`.
- Pinned Python 3.11-compatible dependencies in `requirements.txt` and eliminated runtime dependency on `statsmodels` by computing OLS trendlines in NumPy.
- Gated the in-app Retrain button to `APP_ENV=development` and added a clear missing-artifact error screen.

## [1.0.0] — Initial Release
- Initial Streamlit application with 7 scikit-learn regression/ensemble models and exploratory notebooks.
