"""
ui/pages/sales_prediction.py
============================
Single-record sales prediction page with 80% prediction intervals,
benchmark comparisons, plain-English feature drivers, and 7-model comparison.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.preprocessing import LabelEncoder

from src.data_processing import DATASET_YEAR_MAX, DATASET_YEAR_MIN
from src.prediction import (
    MODEL_NAMES,
    explain_prediction_drivers,
    predict_with_interval,
)
from ui.components import (
    get_cached_model,
    get_model_choices,
    kpi_card,
    render_plotly_chart,
    resolve_selected_model,
    section_header,
)
from ui.theme import BMW_BLUE, COLORBLIND_PALETTE, fmt_inr, plotly_base_layout

PRESETS: dict[str, dict[str, Any] | None] = {
    "Custom Configuration": None,
    "BMW 3 Series — Delhi (Urban Executive)": {
        "model": "3 Series",
        "city": "Delhi",
        "price": 4500000,
        "year": 2024,
        "marketing": 600000,
        "visitors": 350,
        "bookings": 75,
    },
    "BMW 5 Series — Mumbai (Commercial Hub)": {
        "model": "5 Series",
        "city": "Mumbai",
        "price": 6500000,
        "year": 2024,
        "marketing": 500000,
        "visitors": 200,
        "bookings": 40,
    },
    "BMW X5 — Bengaluru (Luxury SUV)": {
        "model": "X5",
        "city": "Bengaluru",
        "price": 9500000,
        "year": 2024,
        "marketing": 800000,
        "visitors": 280,
        "bookings": 60,
    },
    "BMW 7 Series — Chennai (Flagship Saloon)": {
        "model": "7 Series",
        "city": "Chennai",
        "price": 14000000,
        "year": 2025,
        "marketing": 1200000,
        "visitors": 180,
        "bookings": 35,
    },
}


def render(
    model_loaded: bool,
    ml_model: Any,
    le_model: LabelEncoder | None,
    le_city: LabelEncoder | None,
    best_model_name: str,
    default_df: pd.DataFrame,
    model_options: list[str],
    city_options: list[str],
    models_dir: Path,
    interval_context: dict[str, Any] | None = None,
    dark_mode: bool = False,
) -> None:
    """Render the Single-Record Sales Prediction page."""
    section_header(
        "Single-Record Sales Prediction",
        "Estimate expected sales with an 80% prediction interval, local drivers, and cross-model comparison.",
    )

    if not model_loaded or le_model is None or le_city is None:
        st.error("Model artifacts are unavailable. Run `python -m src.train` to generate them.")
        return

    df_ref = default_df

    st.markdown("##### Configuration & Benchmark Scenarios")
    c_mod, c_pre = st.columns([1, 1])
    with c_mod:
        selected_model_str = st.selectbox(
            "Select Model for Prediction",
            get_model_choices(best_model_name),
            index=0,
            help="Choose between the Best Model or any of the 7 trained models.",
        )
    with c_pre:
        selected_preset_name = st.selectbox(
            "Quick Benchmark Scenario",
            list(PRESETS.keys()),
            index=0,
            help="Select a benchmark scenario to populate the input fields below.",
        )

    preset_data = PRESETS.get(selected_preset_name)
    if preset_data:
        def_model = (
            preset_data["model"]
            if preset_data["model"] in model_options
            else (model_options[0] if model_options else "")
        )
        def_city = (
            preset_data["city"]
            if preset_data["city"] in city_options
            else (city_options[0] if city_options else "")
        )
        def_price = int(preset_data["price"])
        def_year = int(preset_data["year"])
        def_mkt = int(preset_data["marketing"])
        def_vis = int(preset_data["visitors"])
        def_bk = int(preset_data["bookings"])
    else:
        def_model = model_options[0] if model_options else ""
        def_city = city_options[0] if city_options else ""
        def_price = int(df_ref["Price"].median())
        def_year = DATASET_YEAR_MAX
        def_mkt = int(df_ref["Marketing_Spend"].median())
        def_vis = int(df_ref["Showroom_Visitors"].median())
        def_bk = int(df_ref["Test_Drive_Bookings"].median())

    model_idx_val = model_options.index(def_model) if def_model in model_options else 0
    city_idx_val = city_options.index(def_city) if def_city in city_options else 0

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("##### Vehicle & Market Details")
            input_model = st.selectbox(
                "BMW Model",
                model_options,
                index=model_idx_val,
                help="BMW vehicle series or SUV nameplate.",
            )
            input_city = st.selectbox(
                "City",
                city_options,
                index=city_idx_val,
                help="Indian dealership market city.",
            )
            input_price = st.number_input(
                "Price (₹)",
                min_value=int(df_ref["Price"].min()),
                max_value=int(df_ref["Price"].max() * 2),
                value=def_price,
                step=50000,
                format="%d",
                help="Ex-showroom price in Indian Rupees (INR).",
            )
            input_year = st.number_input(
                "Year (historical or future)",
                min_value=DATASET_YEAR_MIN,
                max_value=2030,
                value=min(def_year, 2030),
                step=1,
                help="Years above 2025 are outside the training range; tree models hold Year constant at 2025 boundary.",
            )

        with col2:
            st.markdown("##### Marketing & Traffic Inputs")
            input_marketing = st.number_input(
                "Marketing Spend (₹)",
                min_value=0,
                max_value=int(df_ref["Marketing_Spend"].max() * 2),
                value=def_mkt,
                step=10000,
                format="%d",
                help="Campaign budget allocated to this model and city.",
            )
            input_visitors = st.number_input(
                "Showroom Visitors",
                min_value=0,
                max_value=5000,
                value=def_vis,
                step=10,
                help="Observed or projected showroom footfall (demand indicator).",
            )
            input_bookings = st.number_input(
                "Test Drive Bookings",
                min_value=0,
                max_value=1000,
                value=def_bk,
                step=5,
                help="Confirmed test-drive bookings (downstream demand indicator).",
            )

        submitted = st.form_submit_button("Calculate Predicted Sales", width="stretch")

    if submitted:
        if input_bookings > input_visitors and input_visitors > 0:
            st.info(
                "Note: Test Drive Bookings exceed Showroom Visitors; in historical data bookings are typically a fraction of visitors."
            )

        if input_year > DATASET_YEAR_MAX:
            st.warning(
                f"Year {input_year} is beyond historical training data ({DATASET_YEAR_MIN}–{DATASET_YEAR_MAX}). "
                "Tree ensembles cannot extrapolate temporal trends beyond 2025, so the estimate reflects your price, marketing, visitor, and booking inputs."
            )

        active_model, active_model_name = resolve_selected_model(
            selected_model_str, ml_model, best_model_name, models_dir=models_dir
        )

        pred = predict_with_interval(
            active_model,
            le_model,
            le_city,
            input_model,
            input_city,
            input_price,
            input_year,
            input_marketing,
            input_visitors,
            input_bookings,
            interval_context=interval_context,
            active_model_name=active_model_name,
        )

        explanation = explain_prediction_drivers(
            active_model,
            le_model,
            le_city,
            input_model,
            input_city,
            input_price,
            input_year,
            input_marketing,
            input_visitors,
            input_bookings,
            reference_df=df_ref,
        )

        future_label = "FUTURE YEAR ESTIMATE" if input_year > DATASET_YEAR_MAX else "PREDICTION RESULT"
        box_class = (
            "prediction-box prediction-box-future"
            if input_year > DATASET_YEAR_MAX
            else "prediction-box"
        )

        st.markdown(
            f"""
            <div class="{box_class}">
                <div class="prediction-title">{future_label} · {input_year}</div>
                <div class="prediction-number">{pred['units']:,} ± {pred['half_width']:,}</div>
                <div class="prediction-units-label">Estimated Units Sold (80% Interval: {pred['low']:,} – {pred['high']:,} units)</div>
                <div class="prediction-raw">Model: <strong>{active_model_name}</strong> · Raw score: {pred['raw']:.2f} · Interval method: {pred['method']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ── Benchmark comparisons ────────────────────────────────────────────
        b1, b2, b3 = st.columns(3)
        diff_model = pred["units"] - explanation["model_avg"]
        diff_city = pred["units"] - explanation["city_avg"]
        diff_overall = pred["units"] - explanation["overall_avg"]
        b1.markdown(
            kpi_card(
                f"{input_model} Avg",
                f"{explanation['model_avg']:.1f}",
                "historical model mean",
                delta=f"{diff_model:+.1f} units vs model avg",
            ),
            unsafe_allow_html=True,
        )
        b2.markdown(
            kpi_card(
                f"{input_city} Avg",
                f"{explanation['city_avg']:.1f}",
                "historical city mean",
                delta=f"{diff_city:+.1f} units vs city avg",
            ),
            unsafe_allow_html=True,
        )
        b3.markdown(
            kpi_card(
                "Fleet Baseline Avg",
                f"{explanation['overall_avg']:.1f}",
                "all 10,050 records",
                delta=f"{diff_overall:+.1f} units vs overall avg",
            ),
            unsafe_allow_html=True,
        )

        # ── Gauge / Benchmark Bar ────────────────────────────────────────────
        max_axis = max(60, int(pred["high"] * 1.25), int(df_ref["Units_Sold"].max()))
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=pred["units"],
                delta={"reference": round(explanation["model_avg"], 1), "relative": False},
                title={"text": f"Predicted Units vs {input_model} Historical Mean ({explanation['model_avg']:.1f})"},
                gauge={
                    "axis": {"range": [0, max_axis]},
                    "bar": {"color": BMW_BLUE},
                    "steps": [
                        {"range": [0, pred["low"]], "color": "rgba(148, 163, 184, 0.18)"},
                        {"range": [pred["low"], pred["high"]], "color": "rgba(0, 102, 177, 0.25)"},
                    ],
                    "threshold": {
                        "line": {"color": COLORBLIND_PALETTE[1], "width": 4},
                        "thickness": 0.8,
                        "value": explanation["model_avg"],
                    },
                },
            )
        )
        fig_gauge.update_layout(height=270, **plotly_base_layout(dark_mode))
        render_plotly_chart(fig_gauge, dark_mode=dark_mode)
        st.caption(
            "Gauge highlights the 80% prediction interval band in blue and the historical model average in amber."
        )

        st.markdown("---")

        # ── What drives this prediction ──────────────────────────────────────
        col_exp, col_chart = st.columns([1.05, 1.25])
        with col_exp:
            st.markdown("#### What Drives This Prediction")
            for bullet in explanation["bullets"]:
                st.markdown(f"- {bullet}")
            st.caption(
                "Local drivers show how shifting each numerical input from the dataset median "
                "to your chosen value changes the model's estimate."
            )

        with col_chart:
            drv_df = pd.DataFrame(explanation["drivers"]).sort_values("impact_units")
            bar_colors = [
                COLORBLIND_PALETTE[2] if v >= 0 else COLORBLIND_PALETTE[4]
                for v in drv_df["impact_units"]
            ]
            fig_drv = go.Figure(
                go.Bar(
                    x=drv_df["impact_units"],
                    y=drv_df["label"],
                    orientation="h",
                    marker_color=bar_colors,
                    text=[f"{v:+.1f}" for v in drv_df["impact_units"]],
                    textposition="outside",
                )
            )
            fig_drv.add_vline(x=0, line_dash="dash", line_color="#64748b")
            fig_drv.update_layout(
                title="Local Feature Impact vs Dataset Median (Units)",
                xaxis_title="Impact on Predicted Units",
                yaxis_title="",
                **plotly_base_layout(dark_mode),
            )
            render_plotly_chart(fig_drv, dark_mode=dark_mode)

        # ── Compare all 7 models ─────────────────────────────────────────────
        st.markdown("---")
        st.markdown("#### Compare All 7 Models on This Input")
        cmp_rows = []
        for idx, mname in MODEL_NAMES.items():
            try:
                mdl = (
                    active_model
                    if mname == active_model_name
                    else get_cached_model(idx, str(models_dir))
                )
                res = predict_with_interval(
                    mdl,
                    le_model,
                    le_city,
                    input_model,
                    input_city,
                    input_price,
                    input_year,
                    input_marketing,
                    input_visitors,
                    input_bookings,
                    interval_context=interval_context,
                    active_model_name=mname,
                )
                cmp_rows.append(
                    {
                        "Model": mname,
                        "Predicted Units": res["units"],
                        "Range (±)": f"± {res['half_width']}",
                        "80% Interval": f"{res['low']} – {res['high']}",
                        "Raw Score": round(res["raw"], 2),
                    }
                )
            except Exception:
                continue

        if cmp_rows:
            cmp_models_df = pd.DataFrame(cmp_rows)
            c_tbl, c_bar = st.columns([1.1, 1.2])
            with c_tbl:
                st.dataframe(cmp_models_df, width="stretch", hide_index=True)
            with c_bar:
                fig_cmp = go.Figure(
                    go.Bar(
                        x=cmp_models_df["Model"],
                        y=cmp_models_df["Predicted Units"],
                        marker_color=[
                            COLORBLIND_PALETTE[1] if m == best_model_name else BMW_BLUE
                            for m in cmp_models_df["Model"]
                        ],
                        text=cmp_models_df["Predicted Units"],
                        textposition="outside",
                    )
                )
                fig_cmp.update_layout(
                    title="Cross-Model Prediction Comparison",
                    xaxis_title="Model",
                    yaxis_title="Predicted Units Sold",
                    **plotly_base_layout(dark_mode),
                )
                render_plotly_chart(fig_cmp, dark_mode=dark_mode)

        st.markdown("#### Input Parameters Summary")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "BMW Model": input_model,
                        "City": input_city,
                        "Price": fmt_inr(input_price),
                        "Year": input_year,
                        "Marketing Spend": fmt_inr(input_marketing),
                        "Showroom Visitors": input_visitors,
                        "Test Drive Bookings": input_bookings,
                    }
                ]
            ),
            width="stretch",
            hide_index=True,
        )
