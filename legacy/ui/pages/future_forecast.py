"""
ui/pages/future_forecast.py
===========================
Multi-year future scenario forecasting page (2026-2030) with explicit
extrapolation warning and side-by-side Conservative / Base / Optimistic scenarios.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.preprocessing import LabelEncoder

from src.data_processing import (
    DATASET_YEAR_MAX,
    DATASET_YEAR_MIN,
    FORECAST_SCENARIOS,
    FORECAST_YEAR_MAX,
    FORECAST_YEAR_MIN,
    build_future_scenario,
)
from src.prediction import predict_future_year
from ui.components import (
    get_model_choices,
    kpi_card,
    render_plotly_chart,
    resolve_selected_model,
    section_header,
)
from ui.theme import BMW_BLUE, BMW_SEQUENTIAL_SCALE, COLORBLIND_PALETTE, plotly_base_layout


def _filter_scope(
    df: pd.DataFrame, sel_models: list[str], sel_cities: list[str]
) -> pd.DataFrame:
    scoped = df
    if sel_models:
        scoped = scoped[scoped["Model"].isin(sel_models)]
    if sel_cities:
        scoped = scoped[scoped["City"].isin(sel_cities)]
    return scoped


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
    """Render the Future Year Forecast page."""
    section_header(
        "Future Year Sales Forecast (2026–2030)",
        "Compare Conservative, Base, and Optimistic growth assumptions across the locked 2026–2030 horizon.",
    )

    st.markdown(
        """
        <div class="warning-box">
            <strong>Model Extrapolation Notice:</strong> Tree-based models (Gradient Boosting, Random Forest,
            Bagging, AdaBoost) cannot extrapolate temporal trends beyond their 2022–2025 training range
            (<em>Year</em> has near-zero permutation importance). Forecasts for <strong>2026–2030</strong> are
            driven entirely by your annual growth-rate assumptions on price, marketing spend, showroom visitors,
            and test-drive bookings.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not model_loaded or le_model is None or le_city is None:
        st.error("Model artifacts are unavailable. Run `python -m src.train` to generate them.")
        return

    st.markdown("### Forecast Parameters")
    ctrl0, ctrl1, ctrl2 = st.columns([1.2, 1, 2])

    with ctrl0:
        forecast_model_choice = st.selectbox(
            "Forecasting Model Architecture",
            get_model_choices(best_model_name),
            index=0,
            help="Choose which trained model scores the projected scenarios.",
            key="forecast_model_choice",
        )
        active_forecast_model, active_forecast_name = resolve_selected_model(
            forecast_model_choice, ml_model, best_model_name, models_dir=models_dir
        )

    with ctrl1:
        future_year = st.number_input(
            "Target Year (Locked 2026–2030)",
            min_value=FORECAST_YEAR_MIN,
            max_value=FORECAST_YEAR_MAX,
            value=FORECAST_YEAR_MIN,
            step=1,
            help="Horizon is locked to 2026–2030 to avoid compounding multi-decade drift.",
        )

    with ctrl2:
        st.markdown("**Base Scenario Annual Growth Assumptions (%)**")
        base_defaults = FORECAST_SCENARIOS["Base"]
        ga, gb = st.columns(2)
        price_growth = ga.number_input(
            "Price Growth %",
            min_value=-20.0,
            max_value=50.0,
            value=float(base_defaults["price_growth"]),
            step=0.5,
            format="%.1f",
        )
        mkt_growth = ga.number_input(
            "Marketing Growth %",
            min_value=-20.0,
            max_value=100.0,
            value=float(base_defaults["marketing_growth"]),
            step=0.5,
            format="%.1f",
        )
        visitor_growth = gb.number_input(
            "Visitor Growth %",
            min_value=-20.0,
            max_value=50.0,
            value=float(base_defaults["visitor_growth"]),
            step=0.5,
            format="%.1f",
        )
        booking_growth = gb.number_input(
            "Booking Growth %",
            min_value=-20.0,
            max_value=50.0,
            value=float(base_defaults["booking_growth"]),
            step=0.5,
            format="%.1f",
        )

    st.markdown("### Scope Filter (Optional)")
    f1, f2 = st.columns(2)
    sel_models = f1.multiselect("Filter by BMW Model (blank = all)", model_options, default=[])
    sel_cities = f2.multiselect("Filter by City (blank = all)", city_options, default=[])

    st.markdown("---")

    if st.button("Generate Multi-Scenario Forecast", width="stretch"):
        custom_base_rates = {
            "price_growth": price_growth,
            "marketing_growth": mkt_growth,
            "visitor_growth": visitor_growth,
            "booking_growth": booking_growth,
        }
        scenarios_rates = {
            "Conservative": FORECAST_SCENARIOS["Conservative"],
            "Base": custom_base_rates,
            "Optimistic": FORECAST_SCENARIOS["Optimistic"],
        }

        scenario_results: dict[str, pd.DataFrame] = {}
        with st.spinner(f"Building {future_year} scenarios using {active_forecast_name}..."):
            for s_name, s_rates in scenarios_rates.items():
                scen_df = build_future_scenario(default_df, int(future_year), s_rates)
                scen_df = _filter_scope(scen_df, sel_models, sel_cities)
                if scen_df.empty:
                    st.warning("No data in selected scope. Widen your filters.")
                    return
                scored = predict_future_year(
                    active_forecast_model,
                    le_model,
                    le_city,
                    scen_df,
                    interval_context=interval_context,
                    active_model_name=active_forecast_name,
                )
                scored["Scenario"] = s_name
                scenario_results[s_name] = scored

        base_df = scenario_results["Base"]
        cons_df = scenario_results["Conservative"]
        opt_df = scenario_results["Optimistic"]

        # ── Side-by-Side Scenario KPIs ───────────────────────────────────────
        st.markdown(f"### {future_year} Side-by-Side Scenario Comparison ({active_forecast_name})")
        sc1, sc2, sc3 = st.columns(3)
        for col_widget, label, s_df in [
            (sc1, "Conservative Scenario", cons_df),
            (sc2, "Base Scenario (Custom)", base_df),
            (sc3, "Optimistic Scenario", opt_df),
        ]:
            tot = int(s_df["Predicted_Units_Sold"].sum())
            lo = int(s_df["Prediction_Low"].sum())
            hi = int(s_df["Prediction_High"].sum())
            hw = max(1, int(round((hi - lo) / 2.0)))
            rates = scenarios_rates[label.split()[0]]
            col_widget.markdown(
                kpi_card(
                    label,
                    f"{tot:,} ± {hw:,}",
                    f"Sum 80% interval: {lo:,}–{hi:,}",
                    delta=(
                        f"Mkt {rates['marketing_growth']:+.1f}% | "
                        f"Vis {rates['visitor_growth']:+.1f}% | "
                        f"Bk {rates['booking_growth']:+.1f}%"
                    ),
                ),
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Multi-year 2022–2030 Scenario Trajectory ─────────────────────────
        hist_scoped = _filter_scope(default_df, sel_models, sel_cities)
        hist = hist_scoped.groupby("Year")["Units_Sold"].sum().reset_index()
        hist.columns = ["Year", "Units"]
        hist["Series"] = "Historical (2022–2025)"

        traj_frames = [hist]
        for s_name, s_rates in scenarios_rates.items():
            pts = []
            for yr in range(FORECAST_YEAR_MIN, FORECAST_YEAR_MAX + 1):
                yr_df = _filter_scope(build_future_scenario(default_df, yr, s_rates), sel_models, sel_cities)
                yr_pred = predict_future_year(active_forecast_model, le_model, le_city, yr_df)
                pts.append({"Year": yr, "Units": int(yr_pred["Predicted_Units_Sold"].sum()), "Series": s_name})
            traj_frames.append(pd.DataFrame(pts))

        traj_df = pd.concat(traj_frames, ignore_index=True)
        fig_traj = px.line(
            traj_df,
            x="Year",
            y="Units",
            color="Series",
            markers=True,
            title=f"Historical ({DATASET_YEAR_MIN}–{DATASET_YEAR_MAX}) + 2026–2030 Scenarios",
            color_discrete_map={
                "Historical (2022–2025)": BMW_BLUE,
                "Conservative": COLORBLIND_PALETTE[4],
                "Base": COLORBLIND_PALETTE[1],
                "Optimistic": COLORBLIND_PALETTE[2],
            },
            labels={"Units": "Total Units Sold"},
        )
        fig_traj.update_traces(line_width=3, marker={"size": 8})
        fig_traj.add_vline(x=DATASET_YEAR_MAX + 0.5, line_dash="dash", line_color="#64748b")
        fig_traj.update_layout(**plotly_base_layout(dark_mode))
        render_plotly_chart(fig_traj, dark_mode=dark_mode)

        # ── Breakdown charts for Base scenario ───────────────────────────────
        cht1, cht2 = st.columns(2)
        with cht1:
            model_agg = (
                base_df.groupby("Model")["Predicted_Units_Sold"]
                .sum()
                .reset_index()
                .sort_values("Predicted_Units_Sold", ascending=True)
            )
            fig_fm = px.bar(
                model_agg,
                x="Predicted_Units_Sold",
                y="Model",
                orientation="h",
                title=f"{future_year} Base Forecast by BMW Model",
                color="Predicted_Units_Sold",
                color_continuous_scale=BMW_SEQUENTIAL_SCALE,
                labels={"Predicted_Units_Sold": "Predicted Units Sold"},
            )
            fig_fm.update_layout(**plotly_base_layout(dark_mode), coloraxis_showscale=False)
            render_plotly_chart(fig_fm, dark_mode=dark_mode)
            st.caption("Projected units by BMW model under the Base scenario growth assumptions.")

        with cht2:
            scen_model_agg = pd.concat([cons_df, base_df, opt_df], ignore_index=True)
            top_cities = (
                base_df.groupby("City")["Predicted_Units_Sold"]
                .sum()
                .nlargest(10)
                .index.tolist()
            )
            city_cmp = (
                scen_model_agg[scen_model_agg["City"].isin(top_cities)]
                .groupby(["City", "Scenario"])["Predicted_Units_Sold"]
                .sum()
                .reset_index()
            )
            fig_fc = go.Figure()
            for s_name, color in [
                ("Conservative", COLORBLIND_PALETTE[4]),
                ("Base", BMW_BLUE),
                ("Optimistic", COLORBLIND_PALETTE[2]),
            ]:
                sub = city_cmp[city_cmp["Scenario"] == s_name]
                fig_fc.add_trace(
                    go.Bar(name=s_name, x=sub["City"], y=sub["Predicted_Units_Sold"], marker_color=color)
                )
            fig_fc.update_layout(
                barmode="group",
                title=f"{future_year} Top 10 Cities Across Scenarios",
                xaxis_tickangle=-35,
                yaxis_title="Predicted Units Sold",
                **plotly_base_layout(dark_mode),
            )
            render_plotly_chart(fig_fc, dark_mode=dark_mode)
            st.caption("Top 10 cities compared across Conservative, Base, and Optimistic growth scenarios.")

        st.markdown(f"#### {future_year} Base Scenario Table (with 80% Intervals)")
        display_df = base_df[
            [
                "Model",
                "City",
                "Year",
                "Price",
                "Marketing_Spend",
                "Showroom_Visitors",
                "Test_Drive_Bookings",
                "Predicted_Units_Sold",
                "Prediction_Low",
                "Prediction_High",
                "Prediction_Range",
            ]
        ].sort_values("Predicted_Units_Sold", ascending=False)
        st.dataframe(display_df.reset_index(drop=True), width="stretch")

        combined_export = pd.concat([cons_df, base_df, opt_df], ignore_index=True)
        st.download_button(
            f"Download {future_year} Multi-Scenario Forecast CSV",
            data=combined_export.to_csv(index=False).encode("utf-8"),
            file_name=f"bmw_forecast_{future_year}_scenarios.csv",
            mime="text/csv",
        )
