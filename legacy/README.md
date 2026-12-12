# BMW Sales Prediction System

[![CI](https://github.com/your-username/bmw-sales-prediction-system/actions/workflows/ci.yml/badge.svg)](https://github.com/your-username/bmw-sales-prediction-system/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-0066B1?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit 1.50](https://img.shields.io/badge/Streamlit-1.50.0-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn 1.6](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-16A34A.svg)](LICENSE)

An end-to-end, production-ready **Machine Learning & Executive Analytics** web application for forecasting BMW dealership unit sales across Indian cities. Built with **Streamlit**, **scikit-learn**, and **Plotly**, engineered for **$0 free hosting** on Streamlit Community Cloud (with Hugging Face Spaces and Docker fallbacks).

> **Live Demo:** `[Add your Streamlit Cloud URL here after deployment — e.g. https://bmw-sales-prediction.streamlit.app]`

---

## Visual Preview

| Executive Dashboard (Light) | Executive Dashboard (Dark) |
| :---: | :---: |
| ![Dashboard Light](docs/screenshots/dashboard_light.png) | ![Dashboard Dark](docs/screenshots/dashboard_dark.png) |

| Model Evaluation & Temporal Check | Single Prediction + 80% Interval |
| :---: | :---: |
| ![Model Performance](docs/screenshots/model_performance_light.png) | ![Sales Prediction](docs/screenshots/sales_prediction_light.png) |

| 2026–2030 Multi-Scenario Forecast | Mobile Responsive (~390 px) |
| :---: | :---: |
| ![Future Forecast](docs/screenshots/future_forecast_light.png) | ![Mobile View](docs/screenshots/mobile_dashboard.png) |

---

## Key Features

- **Interactive Executive Dashboard**: Filter 2022–2025 sales by Year, BMW Model, and City; dynamically updates all KPIs, Top/Bottom 5 rankings, annual trends, OLS scatter relationships, and filtered CSV exports.
- **7 Trained Regression & Ensemble Models**: Compares Linear Regression, Ridge, Random Forest, Gradient Boosting (top performer), SVR, Bagging, and AdaBoost with 5-fold cross-validation (`models/` total size **6.09 MB**, every file `< 4 MB`).
- **Time-Aware Validation (2022–2024 → 2025)**: Evaluates temporal generalization alongside random 80/20 splits on the Model Performance page.
- **Calibrated 80% Prediction Intervals**: Conformalized Quantile Gradient Boosting (`80.2%` empirical test coverage, mean half-width `± 4.9` units) plus per-model residual intervals displayed as `Predicted units ± range` across single, bulk, and scenario forecasts.
- **Plain-English Explainability**: Global held-out permutation feature importance and local "What drives this prediction" sensitivity analysis with benchmark gauge comparisons.
- **Bulk CSV Scoring & Validation**: Downloadable sample template, 10 MB upload guard, row-level schema/type/range error reporting, progress tracking, and interval-annotated CSV export.
- **2026–2030 Multi-Scenario Forecasting**: Locked horizon with an explicit tree-extrapolation warning and side-by-side **Conservative / Base / Optimistic** projections.
- **Light & Dark BMW Themes**: WCAG AA contrast tokens, colourblind-safe Plotly palette, custom SVG/PNG favicon, and responsive mobile layout.

---

## System Architecture

```mermaid
flowchart LR
    A[data/bmw_sales_data.csv<br/>10,050 rows] --> B[src/data_processing.py<br/>Clean, Impute, Validate]
    B --> C[src/train.py & src/model.py<br/>5-Fold CV + Temporal 2025 Split]
    C --> D[models/<br/>7 Compressed Pickles + Quantile GBR<br/>Total 6.09 MB]
    D --> E[src/prediction.py<br/>Point + 80% Intervals + Local Drivers]
    E --> F[app.py & ui/pages/<br/>8 Streamlit Pages + Light/Dark Themes]
```

---

## Dataset Summary

- **Source**: `data/bmw_sales_data.csv` — **10,050 rows**, **9 columns**, **0 missing values**, **0 duplicate rows**.
- **Scope**: **20 BMW models**, **25 Indian cities**, **Years 2022–2025** (`2,548` / `2,478` / `2,461` / `2,563` rows per year).
- **Columns**:
  - Identifier (dropped before modeling): `Record_ID`
  - Features (`FEATURE_COLUMNS`): `Model`, `City`, `Price` (INR), `Year`, `Marketing_Spend` (INR), `Showroom_Visitors`, `Test_Drive_Bookings`
  - Target (`TARGET_COLUMN`): `Units_Sold`
- **Pearson Correlations with `Units_Sold`**:
  - `Test_Drive_Bookings`: `0.8392`
  - `Showroom_Visitors`: `0.8295`
  - `Marketing_Spend`: `0.7075`
  - `Price`: `-0.3535`
  - `Year`: `-0.0220`

---

## Model Evaluation Results

All metrics below are computed directly from `data/bmw_sales_data.csv` via `python -m src.train` (`scikit-learn==1.6.1`, `random_state=42`):

| Model | 5-Fold CV R² (± Std) | Random Test R² | Random MAE | Random RMSE | Temporal 2025 R² | Temporal 2025 MAE | 80% Half-Width (±) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting** *(Best)* | **0.9561 (± 0.0022)** | **0.9587** | **2.600** | **3.300** | **0.9564** | **2.644** | **4.3** |
| **SVR (RBF)** | 0.9396 (± 0.0027) | 0.9445 | 3.028 | 3.827 | 0.9107 | 3.843 | 4.8 |
| **Bagging** | 0.9374 (± 0.0025) | 0.9418 | 3.081 | 3.918 | 0.9395 | 3.067 | 5.0 |
| **Random Forest** | 0.9372 (± 0.0024) | 0.9419 | 3.092 | 3.915 | 0.9391 | 3.073 | 5.0 |
| **AdaBoost** | 0.9169 (± 0.0033) | 0.9159 | 3.683 | 4.710 | 0.9164 | 3.603 | 5.8 |
| **Ridge** | 0.8666 (± 0.0060) | 0.8669 | 4.563 | 5.924 | 0.8661 | 4.518 | 7.4 |
| **Linear Regression** | 0.8666 (± 0.0060) | 0.8669 | 4.563 | 5.924 | 0.8661 | 4.518 | 7.4 |

### Permutation Feature Importance (Best Model — Test Split)

| Feature | Mean R² Importance | Std |
| :--- | :---: | :---: |
| `Test_Drive_Bookings` | 0.4844 | 0.0166 |
| `Price` | 0.3596 | 0.0084 |
| `Showroom_Visitors` | 0.1917 | 0.0064 |
| `City` | 0.0656 | 0.0025 |
| `Marketing_Spend` | 0.0279 | 0.0010 |
| `Model` | 0.0002 | 0.0001 |
| `Year` | -0.0001 | 0.0001 |

- **Interval Calibration (Conformalized Quantile GBR)**: `80.2%` empirical coverage on the held-out test set (target `80.0%`), conformal margin `0.29`, mean half-width `± 4.9` units.

---

## Quick Start (Local)

```bash
# 1. Create and activate a virtual environment (Python 3.11 recommended)
python3.11 -m venv .venv
source .venv/bin/activate

# 2. Install pinned production dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit application
streamlit run app.py
```

### Retraining Models

All trained artifacts are pre-generated in `models/`. To regenerate every compressed model, temporal split metric, quantile interval model, and feature importance JSON from scratch:

```bash
python -m src.train
```

To enable the in-app **Retrain Model** sidebar button locally, set `APP_ENV=development` (disabled in `production` for free cloud hosting).

### Linting, Tests & Smoke Check

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -v
python scripts/smoke_check.py
```

---

## Project Structure

```text
bmw-sales-prediction-system/
├── .github/workflows/ci.yml        # GitHub Actions CI (ruff + pytest on Python 3.11)
├── .streamlit/config.toml          # BMW theme, headless server, 10 MB upload cap
├── assets/
│   ├── bmw_favicon.png             # Custom geometric favicon
│   ├── bmw_favicon.svg             # Vector favicon source
│   └── style.css                   # Design tokens, Light/Dark CSS, responsive breakpoints
├── data/
│   └── bmw_sales_data.csv          # Historical sales dataset (10,050 rows)
├── deploy/
│   └── huggingface_space_frontmatter.yml
├── docs/screenshots/               # Light, Dark, and Mobile UI captures
├── models/                         # Compressed models (model_1..7, quantile_low/high, JSONs)
├── notebooks/                      # Archival EDA & preprocessing notebooks (outputs cleared)
├── scripts/
│   └── smoke_check.py              # End-to-end health, latency & memory (<800 MB) check
├── src/
│   ├── data_processing.py          # Ingestion, cleaning, bulk validation, scenarios
│   ├── model.py                    # 7-model training, temporal split, conformal intervals
│   ├── paths.py                    # CWD-independent path resolution
│   ├── prediction.py               # Single/bulk inference, intervals, local drivers
│   └── train.py                    # CLI entry point: `python -m src.train`
├── tests/                          # Unit & integration pytest suite (35 tests)
├── ui/
│   ├── components.py               # KPI cards, chart wrapper, cached model resolver
│   ├── theme.py                    # Colour tokens, Light/Dark overrides, Plotly theme
│   └── pages/                      # 8 modular page renderers
├── app.py                          # Streamlit entry point & navigation
├── DEPLOY.md                       # Step-by-step free cloud deployment guide
├── Dockerfile                      # Non-root Python 3.11-slim fallback container
├── CHANGELOG.md
├── CONTRIBUTING.md
├── LICENSE                         # MIT License
└── requirements.txt                # Pinned Python 3.11-compatible dependencies
```

---

## Assumptions & Model Limitations

1. **Synthetic-style dataset**: `data/bmw_sales_data.csv` represents structured Indian dealership sales data curated for portfolio and educational modeling; predictions are **not** intended for real-world financial or inventory decisions.
2. **Correlation vs. causation**: `Showroom_Visitors` (*r* = 0.83) and `Test_Drive_Bookings` (*r* = 0.84) are concurrent buyer-demand outcomes rather than independent marketing levers.
3. **Tree extrapolation boundary**: Tree-based ensembles cannot extrapolate `Year > 2025` beyond historical splits (`Year` importance is near zero). All 2026–2030 forecasts are conditional simulations driven by user growth assumptions.
4. **Unseen categories**: Unseen vehicle models or cities map safely to fallback class `0` via `safe_encode()` rather than crashing, which reduces specificity for out-of-vocabulary inputs.
5. **Local environment note**: Verified locally with `pytest` (35/35), `ruff`, `scripts/smoke_check.py` (224.7 MB peak RSS), and headless Chrome screenshots; `requirements.txt` pins versions compatible with Python 3.11 (as configured in CI and `Dockerfile`).

---

## Deployment

See **[DEPLOY.md](DEPLOY.md)** for step-by-step instructions to push to GitHub and deploy for free on **Streamlit Community Cloud** (or fallback to Hugging Face Spaces / Docker).

---

## Author & License

- **Author:** `[Your Name]` — `[GitHub](https://github.com/your-username)` · `[LinkedIn](https://linkedin.com/in/your-profile)`
- **License:** Released under the [MIT License](LICENSE).
