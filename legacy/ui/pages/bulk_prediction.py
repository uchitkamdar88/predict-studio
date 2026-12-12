"""
ui/pages/bulk_prediction.py
===========================
Batch CSV prediction page with schema validation, 80% prediction intervals,
and downloadable output.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from sklearn.preprocessing import LabelEncoder

from src.data_processing import FEATURE_COLUMNS, load_data, validate_bulk_dataframe
from src.prediction import predict_bulk_with_intervals
from ui.components import get_model_choices, kpi_card, resolve_selected_model, section_header

MAX_UPLOAD_BYTES: int = 10 * 1024 * 1024  # 10 MB


def render(
    model_loaded: bool,
    ml_model: Any,
    le_model: LabelEncoder | None,
    le_city: LabelEncoder | None,
    best_model_name: str,
    default_df: pd.DataFrame,
    models_dir: Path,
    interval_context: dict[str, Any] | None = None,
) -> None:
    """Render the Bulk Prediction page."""
    section_header(
        "Bulk Prediction Tool",
        "Validate batch CSV schemas, generate predictions with 80% intervals, and export results.",
    )

    st.markdown(
        f"""
        <div class="info-box">
            Upload a CSV (max 10 MB) with these required columns:
            <strong>{', '.join(FEATURE_COLUMNS)}</strong><br>
            <em>Outputs include point predictions (Predicted_Units_Sold) and calibrated 80% intervals (Prediction_Low, Prediction_High, Prediction_Range).</em>
        </div>
        """,
        unsafe_allow_html=True,
    )

    template_df = default_df[FEATURE_COLUMNS].head(5).copy()
    st.download_button(
        "Download Sample Template CSV",
        data=template_df.to_csv(index=False).encode("utf-8"),
        file_name="bmw_bulk_template.csv",
        mime="text/csv",
    )

    st.markdown("---")

    col_upload, col_select = st.columns([1.2, 1])
    with col_upload:
        bulk_file = st.file_uploader("Upload CSV for Bulk Prediction", type=["csv"])
    with col_select:
        bulk_model_choice = st.selectbox(
            "Select Model for Bulk Inference",
            get_model_choices(best_model_name),
            index=0,
            help="Choose which model to execute batch predictions with.",
            key="bulk_model_choice",
        )

    if bulk_file is not None:
        if getattr(bulk_file, "size", 0) > MAX_UPLOAD_BYTES:
            st.error("Uploaded file exceeds the 10 MB size limit. Please split your CSV.")
            return

        if not model_loaded or le_model is None or le_city is None:
            st.error("Model artifacts are unavailable. Run `python -m src.train` first.")
            return

        try:
            bulk_df = load_data(bulk_file)
            normalized_df, validation_errors = validate_bulk_dataframe(bulk_df)

            st.markdown(f"**Preview — {len(bulk_df):,} rows detected**")
            st.dataframe(bulk_df.head(5), width="stretch")

            if validation_errors:
                st.warning(
                    f"Detected {len(validation_errors)} validation issue(s). "
                    "Review the row-level error report below."
                )
                st.dataframe(
                    pd.DataFrame(validation_errors[:100]),
                    width="stretch",
                    hide_index=True,
                )
                if any(err["row"] == 0 for err in validation_errors):
                    return

            active_bulk_model, active_bulk_name = resolve_selected_model(
                bulk_model_choice, ml_model, best_model_name, models_dir=models_dir
            )

            if st.button("Run Bulk Predictions", width="stretch"):
                progress = st.progress(0, text="Validating & preparing features...")
                progress.progress(45, text=f"Scoring {len(normalized_df):,} records with {active_bulk_name}...")
                result_df = predict_bulk_with_intervals(
                    active_bulk_model,
                    le_model,
                    le_city,
                    normalized_df,
                    interval_context=interval_context,
                    active_model_name=active_bulk_name,
                )
                progress.progress(100, text="Scoring complete.")

                total_units = int(result_df["Predicted_Units_Sold"].sum())
                total_low = int(result_df["Prediction_Low"].sum())
                total_high = int(result_df["Prediction_High"].sum())

                st.markdown(
                    f'<div class="success-box">Predictions generated using <strong>{active_bulk_name}</strong> for {len(result_df):,} records.</div>',
                    unsafe_allow_html=True,
                )

                k1, k2, k3 = st.columns(3)
                k1.markdown(kpi_card("Rows Scored", f"{len(result_df):,}"), unsafe_allow_html=True)
                k2.markdown(
                    kpi_card("Total Predicted Units", f"{total_units:,}", f"80% sum range: {total_low:,}–{total_high:,}"),
                    unsafe_allow_html=True,
                )
                k3.markdown(
                    kpi_card("Mean Units / Row", f"{result_df['Predicted_Units_Sold'].mean():.1f}"),
                    unsafe_allow_html=True,
                )

                st.dataframe(result_df, width="stretch")

                st.download_button(
                    "Download Predictions CSV",
                    data=result_df.to_csv(index=False).encode("utf-8"),
                    file_name="bmw_bulk_predictions.csv",
                    mime="text/csv",
                )

        except ValueError as ve:
            st.markdown(f'<div class="warning-box">{ve}</div>', unsafe_allow_html=True)
        except Exception as exc:
            st.error(f"Error processing uploaded CSV: {exc}")
