"""
ui/pages/data_cleaning.py
=========================
Automated Data Cleaning Pipeline page.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_processing import clean_dataset, load_data
from ui.components import render_plotly_chart, section_header
from ui.theme import BMW_BLUE, plotly_base_layout


def render(default_df: pd.DataFrame, dark_mode: bool = False) -> None:
    """Render the Data Cleaning page."""
    section_header(
        "Automated Data Cleaning Pipeline",
        "Standardize placeholder strings, coerce numeric types, impute missing values, and deduplicate.",
    )

    st.markdown(
        '<div class="info-box">Upload a raw CSV or use the default dataset. The cleaning pipeline handles missing values, duplicates, and type coercions without removing valid data.</div>',
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader("Upload CSV to clean (optional)", type=["csv"], key="clean_up")
    raw_df = load_data(uploaded) if uploaded is not None else default_df.copy()

    st.markdown("#### Raw Data Preview (first 8 rows)")
    st.dataframe(raw_df.head(8), width="stretch")

    if st.button("Run Data Cleaning", width="stretch"):
        with st.spinner("Cleaning dataset..."):
            cleaned_df, stats = clean_dataset(raw_df)

        st.markdown("### Before vs After Cleaning")
        col_s, col_p = st.columns(2)
        with col_s:
            removed_color = "removed" if stats["duplicates_removed"] > 0 else "zero"
            missing_color = "zero" if stats["missing_after"] == 0 else ""
            st.markdown(
                f"""
                <div class="summary-container">
                    <div class="summary-metric">
                        <span class="summary-key">Rows Before</span>
                        <span class="summary-val">{stats['rows_before']:,}</span>
                    </div>
                    <div class="summary-metric">
                        <span class="summary-key">Rows After</span>
                        <span class="summary-val">{stats['rows_after']:,}</span>
                    </div>
                    <div class="summary-metric">
                        <span class="summary-key">Missing Values Before</span>
                        <span class="summary-val">{stats['missing_before']:,}</span>
                    </div>
                    <div class="summary-metric">
                        <span class="summary-key">Missing Values After</span>
                        <span class="summary-val {missing_color}">{stats['missing_after']:,}</span>
                    </div>
                    <div class="summary-metric">
                        <span class="summary-key">Duplicates Removed</span>
                        <span class="summary-val {removed_color}">{stats['duplicates_removed']:,}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_p:
            fig_clean = go.Figure(
                data=[
                    go.Bar(
                        name="Before",
                        x=["Rows", "Missing", "Duplicates"],
                        y=[stats["rows_before"], stats["missing_before"], stats["duplicates_removed"]],
                        marker_color=BMW_BLUE,
                    ),
                    go.Bar(
                        name="After",
                        x=["Rows", "Missing", "Duplicates"],
                        y=[stats["rows_after"], stats["missing_after"], 0],
                        marker_color="#16a34a",
                    ),
                ]
            )
            fig_clean.update_layout(
                barmode="group",
                title="Before vs After — at a glance",
                **plotly_base_layout(dark_mode),
            )
            render_plotly_chart(fig_clean, dark_mode=dark_mode)

        st.markdown("#### Cleaned Dataset Preview")
        st.dataframe(cleaned_df.head(10), width="stretch")

        csv_bytes = cleaned_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Cleaned CSV",
            data=csv_bytes,
            file_name="bmw_sales_cleaned.csv",
            mime="text/csv",
        )
