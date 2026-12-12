"""
ui/pages/dataset_upload.py
==========================
Dataset Inspection & Upload page.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.data_processing import get_dataset_summary, load_data
from ui.components import section_header


def render(default_df: pd.DataFrame) -> None:
    """Render the Dataset & Upload page."""
    section_header(
        "Dataset Inspection & Upload",
        "Inspect schema, summary statistics, missing values, and upload custom CSV files.",
    )

    uploaded = st.file_uploader(
        "Upload a custom CSV dataset (leave empty to inspect the default dataset)",
        type=["csv"],
    )

    df_active = default_df
    if uploaded is not None:
        try:
            df_active = load_data(uploaded)
            st.markdown(
                '<div class="success-box">CSV uploaded and loaded successfully.</div>',
                unsafe_allow_html=True,
            )
        except Exception as exc:
            st.markdown(
                f'<div class="warning-box">Could not read file: {exc}</div>',
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            '<div class="info-box">Showing default BMW sales dataset. Upload a custom CSV to inspect new records.</div>',
            unsafe_allow_html=True,
        )

    summary = get_dataset_summary(df_active)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows", f"{summary['n_rows']:,}")
    m2.metric("Columns", summary["n_cols"])
    m3.metric("Missing Values", summary["total_missing"])
    m4.metric("Duplicate Rows", summary["duplicate_rows"])

    if summary.get("year_range"):
        st.markdown(
            f'<div class="info-box">Dataset Year Range: <strong>{summary["year_range"][0]} – {summary["year_range"][1]}</strong></div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("#### Columns & Types")
        dtype_df = pd.DataFrame(
            {
                "Column": list(summary["dtypes"].keys()),
                "Data Type": list(summary["dtypes"].values()),
                "Missing Values": [summary["missing_per_col"][c] for c in summary["dtypes"]],
            }
        )
        st.dataframe(dtype_df, width="stretch", hide_index=True)

    with col_right:
        st.markdown("#### Summary Statistics")
        st.dataframe(summary["describe"].round(2), width="stretch")

    st.markdown("---")
    st.markdown("#### Dataset Preview")
    max_rows = max(5, min(500, summary["n_rows"]))
    default_rows = min(20, max_rows)
    rows_to_show = st.slider("Rows to display", 5, max_rows, default_rows)
    st.dataframe(df_active.head(rows_to_show), width="stretch")
