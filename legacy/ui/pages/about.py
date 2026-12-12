"""
ui/pages/about.py
=================
Transparent documentation of dataset provenance, correlation vs causation,
tree extrapolation limits, and intended portfolio/educational use.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from ui.components import kpi_card, section_header


def render(default_df: pd.DataFrame, eval_artifacts: dict[str, Any] | None = None) -> None:
    """Render the About Data & Model Limits page."""
    section_header(
        "About the Data & Model Limits",
        "Dataset characteristics, causal caveats, extrapolation constraints, and intended scope.",
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(kpi_card("Historical Rows", f"{len(default_df):,}", "2022–2025"), unsafe_allow_html=True)
    c2.markdown(kpi_card("BMW Models", f"{default_df['Model'].nunique()}", "nameplates"), unsafe_allow_html=True)
    c3.markdown(kpi_card("Indian Cities", f"{default_df['City'].nunique()}", "regional markets"), unsafe_allow_html=True)
    c4.markdown(kpi_card("Intended Use", "Educational", "Portfolio & demo"), unsafe_allow_html=True)

    st.markdown("---")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("### Dataset Provenance & Structure")
        st.markdown(
            """
            - **Synthetic-style dealership table**: 10,050 records spanning 2022–2025 across 20 BMW vehicle
              models and 25 Indian cities.
            - **Zero missing values / duplicates** in the canonical CSV (`data/bmw_sales_data.csv`);
              `Record_ID` is a unique row identifier and is excluded from all model features.
            - **Features**: `Model`, `City`, `Price` (INR), `Year`, `Marketing_Spend` (INR),
              `Showroom_Visitors`, and `Test_Drive_Bookings` predicting `Units_Sold`.
            """
        )

        st.markdown("### Correlation vs. Causation")
        corr_vis = default_df["Showroom_Visitors"].corr(default_df["Units_Sold"])
        corr_bk = default_df["Test_Drive_Bookings"].corr(default_df["Units_Sold"])
        corr_mkt = default_df["Marketing_Spend"].corr(default_df["Units_Sold"])
        corr_prc = default_df["Price"].corr(default_df["Units_Sold"])
        st.markdown(
            f"""
            - **Demand outcomes vs. policy levers**: `Test_Drive_Bookings` (*r* = {corr_bk:.2f}) and
              `Showroom_Visitors` (*r* = {corr_vis:.2f}) correlate strongly with `Units_Sold` because they
              reflect concurrent customer demand in the same period—they are **not** independent control levers.
            - **Direct levers**: `Marketing_Spend` (*r* = {corr_mkt:.2f}) and `Price` (*r* = {corr_prc:.2f})
              represent commercial inputs, while visitor and booking counts co-move with demand.
            """
        )

    with col_b:
        st.markdown("### Model & Extrapolation Limits")
        st.markdown(
            """
            - **Tree extrapolation limit**: Gradient Boosting, Random Forest, Bagging, and AdaBoost partition
              observed feature ranges (2022–2025). When predicting `Year > 2025`, tree splits treat `Year`
              as clamped to the 2025 leaf region (`Year` permutation importance is ~0.000).
            - **Scenario forecasts**: All 2026–2030 projections are conditional *what-if* simulations driven by
              user-supplied growth rates rather than learned macroeconomic time-series trends.
            - **Prediction intervals**: Single, bulk, and scenario predictions report 80% intervals calibrated
              via Conformalized Quantile Regression on held-out residuals—useful for communicating uncertainty,
              not formal financial risk guarantees.
            """
        )

        q_cal = (eval_artifacts or {}).get("quantile_calibration", {})
        if q_cal:
            st.markdown(
                f"""
                <div class="info-box">
                    <strong>Verified Interval Calibration:</strong> Conformalized Quantile Gradient Boosting
                    achieved <strong>{q_cal.get('empirical_test_coverage', 0.8) * 100:.1f}%</strong> empirical
                    coverage on the 20% test split (mean half-width ± {q_cal.get('mean_half_width', 0.0):.1f} units).
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("### Intended Scope")
        st.markdown(
            """
            This application is built strictly as a **portfolio and educational ML engineering project**
            demonstrating tabular regression, cross-validation, temporal validation, conformal intervals,
            and clean Streamlit deployment. It should **not** be used for real-world dealership inventory
            planning, pricing, or financial forecasting.
            """
        )
