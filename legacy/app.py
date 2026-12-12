"""
BMW Sales Prediction System
===========================
Streamlit application entry point.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import os

import pandas as pd
import sklearn
import streamlit as st

from src.data_processing import DATASET_YEAR_MAX, DATASET_YEAR_MIN, FORECAST_YEAR_MAX, load_data
from src.model import get_model_and_encoders, load_evaluation_artifacts, retrain_model
from src.paths import get_assets_dir, get_default_data_path, get_default_models_dir
from src.prediction import load_interval_context
from ui.pages import (
    about,
    bulk_prediction,
    dashboard,
    data_cleaning,
    dataset_upload,
    future_forecast,
    model_performance,
    sales_prediction,
)
from ui.theme import APP_VERSION, load_css

ASSETS_DIR = get_assets_dir()
FAVICON_PATH = ASSETS_DIR / "bmw_favicon.png"

# ─────────────────────────────────────────────────────────────────────────────
# Page configuration (must be the first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="BMW Sales Prediction System",
    page_icon=str(FAVICON_PATH) if FAVICON_PATH.is_file() else None,
    layout="wide",
    initial_sidebar_state="auto",
)

DATA_PATH = get_default_data_path()
MODELS_DIR = get_default_models_dir()
IS_DEV = os.environ.get("APP_ENV", "production").strip().lower() == "development"

NAV_GROUPS: list[tuple[str, list[str]]] = [
    ("Analytics", ["Dashboard", "Dataset & Upload", "Data Cleaning"]),
    (
        "Modeling & Forecast",
        ["Model Performance", "Sales Prediction", "Bulk Prediction", "Future Year Forecast"],
    ),
    ("Documentation", ["About Data & Limits"]),
]
ALL_PAGES: list[str] = [p for _, opts in NAV_GROUPS for p in opts]

if "nav_page" not in st.session_state:
    qp_page = st.query_params.get("page", "")
    st.session_state["nav_page"] = qp_page if qp_page in ALL_PAGES else "Dashboard"

if "theme_choice" not in st.session_state:
    qp_theme = st.query_params.get("theme", "").strip().title()
    st.session_state["theme_choice"] = qp_theme if qp_theme in ("Light", "Dark") else "Light"


def _select_group_page(group_key: str) -> None:
    """Sync active navigation page when a grouped radio section changes."""
    chosen = st.session_state.get(group_key)
    if chosen:
        st.session_state["nav_page"] = chosen


@st.cache_data(show_spinner=False)
def get_default_data() -> pd.DataFrame:
    """Load and cache the historical BMW sales dataset."""
    return load_data(DATA_PATH)


@st.cache_resource(show_spinner=False)
def load_ml_pipeline():
    """Load and cache the trained best model, encoders, intervals, and diagnostics."""
    pipeline_tuple = get_model_and_encoders(
        models_dir=MODELS_DIR, data_path=DATA_PATH, auto_train=False
    )
    interval_ctx = load_interval_context(models_dir=MODELS_DIR)
    eval_artifacts = load_evaluation_artifacts(models_dir=MODELS_DIR)
    return pipeline_tuple, interval_ctx, eval_artifacts


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar Navigation & Theme Switcher
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand-box"><div class="sidebar-brand-title">BMW ANALYTICS</div>'
        '<div class="sidebar-brand-sub">SALES INTELLIGENCE SUITE</div></div>',
        unsafe_allow_html=True,
    )

    active_page = st.session_state["nav_page"]
    for idx, (group_label, options) in enumerate(NAV_GROUPS):
        st.markdown(f'<div class="sidebar-group-label">{group_label}</div>', unsafe_allow_html=True)
        group_key = f"nav_group_{idx}"
        selected_idx = options.index(active_page) if active_page in options else None
        st.radio(
            group_label,
            options,
            index=selected_idx,
            key=group_key,
            on_change=_select_group_page,
            args=(group_key,),
            label_visibility="collapsed",
        )

    st.markdown("---")
    theme_choice = st.radio(
        "Appearance",
        ["Light", "Dark"],
        key="theme_choice",
        horizontal=True,
        help="Switch UI and chart theme between Light and Dark mode.",
    )
    dark_mode = theme_choice == "Dark"

    if IS_DEV:
        st.markdown("---")
        st.markdown('<div class="sidebar-group-label">Development</div>', unsafe_allow_html=True)
        if st.button("Retrain Model", width="stretch"):
            with st.spinner("Retraining all models..."):
                try:
                    retrain_model(data_path=DATA_PATH, models_dir=MODELS_DIR)
                    st.cache_resource.clear()
                    st.cache_data.clear()
                    st.success("Models retrained.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Retrain failed: {exc}")

    st.markdown("---")
    st.markdown(
        f"""
        <div style="font-size:0.75rem; color:#CBD5E1; text-align:center; line-height:1.6;">
            Training data: {DATASET_YEAR_MIN}–{DATASET_YEAR_MAX}<br>
            Forecast horizon: 2026–{FORECAST_YEAR_MAX}
        </div>
        """,
        unsafe_allow_html=True,
    )

load_css(ASSETS_DIR / "style.css", dark_mode=dark_mode)

# ─────────────────────────────────────────────────────────────────────────────
# Branded Header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="main-header">
        <h1>BMW Sales Prediction System</h1>
        <span class="system-status-pill"><span class="status-pulse-dot"></span> LIVE SYSTEM</span>
        <span class="header-badge">7 Models</span>
        <span class="header-badge">80% Conformal Intervals</span>
        <span class="header-badge">Temporal 2025 Validation</span>
        <span class="header-badge">2026–2030 Scenarios</span>
        <p class="subtitle">Executive Sales Analytics &amp; Multi-Year Forecasting Platform · Powered by Scikit-Learn</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# Load Resources (clear error screen if missing)
# ─────────────────────────────────────────────────────────────────────────────
ml_model = None
le_model = None
le_city = None
metrics: dict[str, float] = {}
y_test = None
y_pred = None
all_model_results: list[dict] = []
best_model_name = "N/A"
interval_context: dict = {}
eval_artifacts: dict = {}
model_loaded = False
artifact_error: str | None = None

try:
    pipeline_tuple, interval_context, eval_artifacts = load_ml_pipeline()
    (
        ml_model,
        le_model,
        le_city,
        metrics,
        y_test,
        y_pred,
        all_model_results,
        best_model_name,
    ) = pipeline_tuple
    model_loaded = True
except FileNotFoundError as exc:
    artifact_error = str(exc)
except Exception as exc:
    artifact_error = f"Unable to load model artifacts: {exc}"

try:
    default_df = get_default_data()
except Exception as exc:
    st.error(f"Dataset could not be loaded from `{DATA_PATH}`: {exc}")
    st.stop()

if artifact_error:
    st.error(
        "Model artifacts could not be loaded. "
        "Please generate them locally with `python -m src.train` before launching the app.\n\n"
        f"Details: {artifact_error}"
    )

MODEL_OPTIONS = sorted(le_model.classes_.tolist()) if model_loaded and le_model is not None else []
CITY_OPTIONS = sorted(le_city.classes_.tolist()) if model_loaded and le_city is not None else []

# ─────────────────────────────────────────────────────────────────────────────
# Page Routing
# ─────────────────────────────────────────────────────────────────────────────
page = st.session_state["nav_page"]

if page == "Dashboard":
    dashboard.render(default_df, dark_mode=dark_mode)
elif page == "Dataset & Upload":
    dataset_upload.render(default_df)
elif page == "Data Cleaning":
    data_cleaning.render(default_df, dark_mode=dark_mode)
elif page == "Model Performance":
    model_performance.render(
        model_loaded=model_loaded,
        best_model_name=best_model_name,
        metrics=metrics,
        y_test=y_test,
        y_pred=y_pred,
        all_model_results=all_model_results,
        eval_artifacts=eval_artifacts,
        dark_mode=dark_mode,
    )
elif page == "Sales Prediction":
    sales_prediction.render(
        model_loaded=model_loaded,
        ml_model=ml_model,
        le_model=le_model,
        le_city=le_city,
        best_model_name=best_model_name,
        default_df=default_df,
        model_options=MODEL_OPTIONS,
        city_options=CITY_OPTIONS,
        models_dir=MODELS_DIR,
        interval_context=interval_context,
        dark_mode=dark_mode,
    )
elif page == "Bulk Prediction":
    bulk_prediction.render(
        model_loaded=model_loaded,
        ml_model=ml_model,
        le_model=le_model,
        le_city=le_city,
        best_model_name=best_model_name,
        default_df=default_df,
        models_dir=MODELS_DIR,
        interval_context=interval_context,
    )
elif page == "Future Year Forecast":
    future_forecast.render(
        model_loaded=model_loaded,
        ml_model=ml_model,
        le_model=le_model,
        le_city=le_city,
        best_model_name=best_model_name,
        default_df=default_df,
        model_options=MODEL_OPTIONS,
        city_options=CITY_OPTIONS,
        models_dir=MODELS_DIR,
        interval_context=interval_context,
        dark_mode=dark_mode,
    )
elif page == "About Data & Limits":
    about.render(default_df, eval_artifacts=eval_artifacts)

# ─────────────────────────────────────────────────────────────────────────────
# Footer with GitHub Link & Model/Version Stamp
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    f"""
    <div class="footer-text">
        BMW Sales Prediction System &nbsp;·&nbsp; v{APP_VERSION} &nbsp;·&nbsp;
        Active Model: <strong>{best_model_name}</strong> (scikit-learn {sklearn.__version__}) &nbsp;·&nbsp;
        <a href="https://github.com/your-username/bmw-sales-prediction-system" target="_blank" rel="noopener noreferrer">GitHub Repository</a>
    </div>
    """,
    unsafe_allow_html=True,
)
