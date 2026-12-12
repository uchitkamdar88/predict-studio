"""
ui/pages/model_performance.py
=============================
Model Evaluation & Performance comparison page, including random-split vs
time-aware (2022-2024 -> 2025) evaluation and permutation feature importance.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ui.components import kpi_card, render_plotly_chart, section_header
from ui.theme import BMW_ACCENT, BMW_BLUE, COLORBLIND_PALETTE, plotly_base_layout


def render(
    model_loaded: bool,
    best_model_name: str,
    metrics: dict[str, float],
    y_test: np.ndarray,
    y_pred: np.ndarray,
    all_model_results: list[dict[str, Any]],
    eval_artifacts: dict[str, Any] | None = None,
    dark_mode: bool = False,
) -> None:
    """Render the Model Performance page."""
    section_header(
        "Model Evaluation & Performance",
        "Random-split CV metrics, 2025 temporal sanity check, feature importance, and residual diagnostics.",
    )

    if not model_loaded:
        st.error("Model artifacts are not available. Run `python -m src.train` to generate them.")
        return

    artifacts = eval_artifacts or {}
    temporal_data = artifacts.get("temporal_metrics", {})
    fi_data = artifacts.get("feature_importance", {})
    q_cal = artifacts.get("quantile_calibration", {})

    temporal_lookup = {m["name"]: m for m in temporal_data.get("models", [])}
    best_temporal = temporal_lookup.get(best_model_name, {})

    st.markdown(
        f'<div class="success-box"><strong>Top Ranked Model: {best_model_name}</strong> — Selected by highest 5-fold cross-validated R²</div>',
        unsafe_allow_html=True,
    )

    # ── Side-by-side Random Split vs Temporal 2025 Sanity Check ────────────────
    col_rand, col_temp = st.columns(2)
    with col_rand:
        st.markdown("#### Random 80/20 Test Split")
        r1, r2, r3 = st.columns(3)
        r1.markdown(kpi_card("Test R²", f"{metrics['R2']:.4f}", "2,010 held-out rows"), unsafe_allow_html=True)
        r2.markdown(kpi_card("MAE", f"{metrics['MAE']:.3f}", "units sold"), unsafe_allow_html=True)
        r3.markdown(kpi_card("RMSE", f"{metrics['RMSE']:.3f}", "units sold"), unsafe_allow_html=True)

    with col_temp:
        st.markdown("#### Time-Aware Check (Train 2022–2024 → Test 2025)")
        if best_temporal:
            t1, t2, t3 = st.columns(3)
            r2_delta = best_temporal["R2"] - metrics["R2"]
            t1.markdown(
                kpi_card(
                    "2025 R²",
                    f"{best_temporal['R2']:.4f}",
                    f"{temporal_data.get('test_rows', 2563):,} rows in 2025",
                    delta=f"{r2_delta:+.4f} vs random split",
                ),
                unsafe_allow_html=True,
            )
            t2.markdown(kpi_card("2025 MAE", f"{best_temporal['MAE']:.3f}", "units sold"), unsafe_allow_html=True)
            t3.markdown(kpi_card("2025 RMSE", f"{best_temporal['RMSE']:.3f}", "units sold"), unsafe_allow_html=True)
        else:
            st.info("Temporal split metrics unavailable. Run `python -m src.train` to compute them.")

    if q_cal:
        cov_pct = q_cal.get("empirical_test_coverage", 0.8) * 100
        mean_hw = q_cal.get("mean_half_width", 0.0)
        st.markdown(
            f'<div class="info-box"><strong>Calibrated 80% Prediction Intervals:</strong> '
            f'Conformalized quantile Gradient Boosting achieves <strong>{cov_pct:.1f}%</strong> empirical '
            f'coverage on the test split (mean interval half-width: <strong>± {mean_hw:.1f} units</strong>).</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("### All-Model Comparison: Random Split vs 2025 Temporal Holdout")

    if all_model_results:
        rows = []
        for r in all_model_results:
            t_entry = temporal_lookup.get(r["name"], {})
            rows.append(
                {
                    "Model": r["name"],
                    "CV R² Mean": round(r["cv_r2_mean"], 4),
                    "CV R² Std": round(r["cv_r2_std"], 4),
                    "Random Test R²": round(r["R2"], 4),
                    "Temporal 2025 R²": round(t_entry["R2"], 4) if t_entry else None,
                    "MAE": round(r["MAE"], 3),
                    "Temporal 2025 MAE": round(t_entry["MAE"], 3) if t_entry else None,
                    "80% Range (±)": round(r.get("interval_half_width_80", 0.0), 1),
                }
            )
        cmp_df = pd.DataFrame(rows).sort_values("CV R² Mean", ascending=False).reset_index(drop=True)

        def _highlight_best(row: pd.Series) -> list[str]:
            if row["Model"] == best_model_name:
                return ["background-color: rgba(0, 102, 177, 0.14); font-weight: bold;"] * len(row)
            return [""] * len(row)

        st.dataframe(
            cmp_df.style.apply(_highlight_best, axis=1),
            width="stretch",
            hide_index=True,
        )

        # ── CV R² vs Temporal 2025 R² comparison chart ────────────────────────
        st.markdown("#### Random CV R² vs Temporal 2025 R² by Model")
        fig_cv = go.Figure()
        fig_cv.add_trace(
            go.Bar(
                name="5-Fold CV R²",
                x=[r["name"] for r in all_model_results],
                y=[r["cv_r2_mean"] for r in all_model_results],
                error_y={
                    "type": "data",
                    "array": [r["cv_r2_std"] for r in all_model_results],
                    "visible": True,
                    "color": "#64748b",
                    "thickness": 1.5,
                    "width": 6,
                },
                marker_color=BMW_BLUE,
                text=[f"{r['cv_r2_mean']:.3f}" for r in all_model_results],
                textposition="outside",
            )
        )
        if temporal_lookup:
            fig_cv.add_trace(
                go.Bar(
                    name="Temporal 2025 R²",
                    x=[r["name"] for r in all_model_results],
                    y=[temporal_lookup.get(r["name"], {}).get("R2", 0.0) for r in all_model_results],
                    marker_color=COLORBLIND_PALETTE[1],
                    text=[
                        f"{temporal_lookup.get(r['name'], {}).get('R2', 0.0):.3f}"
                        for r in all_model_results
                    ],
                    textposition="outside",
                )
            )
        fig_cv.update_layout(
            barmode="group",
            title="Random Cross-Validation R² vs Out-of-Time 2025 R²",
            xaxis_title="Model",
            yaxis_title="R² Score",
            yaxis={"range": [0.75, 1.04]},
            **plotly_base_layout(dark_mode),
        )
        render_plotly_chart(fig_cv, dark_mode=dark_mode)

        # ── Permutation Feature Importance ───────────────────────────────────
        perm_items = fi_data.get("permutation_importance", [])
        if perm_items:
            st.markdown("---")
            st.markdown(f"### Global Feature Importance (Permutation R² Drop — {best_model_name})")
            fi_df = pd.DataFrame(perm_items).sort_values("importance_mean", ascending=True)
            fig_fi = go.Figure(
                go.Bar(
                    x=fi_df["importance_mean"],
                    y=fi_df["feature"],
                    orientation="h",
                    error_x={
                        "type": "data",
                        "array": fi_df["importance_std"],
                        "visible": True,
                        "color": "#64748b",
                    },
                    marker_color=BMW_ACCENT,
                    text=[f"{v:.3f}" for v in fi_df["importance_mean"]],
                    textposition="outside",
                )
            )
            fig_fi.update_layout(
                title="Held-Out Test Permutation Importance (Mean R² Decrease When Shuffled)",
                xaxis_title="Mean R² Importance",
                yaxis_title="Feature",
                **plotly_base_layout(dark_mode),
            )
            render_plotly_chart(fig_fi, dark_mode=dark_mode)
            st.caption(
                "Note: Test_Drive_Bookings and Showroom_Visitors carry high predictive weight because "
                "they are downstream dealership demand indicators, whereas Year contributes near zero."
            )

        st.markdown("#### Best Hyperparameters per Model")
        for r in all_model_results:
            star = " [Top Performer]" if r["name"] == best_model_name else ""
            with st.expander(f"{r['name']}{star}", expanded=(r["name"] == best_model_name)):
                if r["best_params"]:
                    hp_df = pd.DataFrame(
                        [{"Hyperparameter": k, "Value": str(v)} for k, v in r["best_params"].items()]
                    )
                    st.dataframe(hp_df, width="stretch", hide_index=True)
                else:
                    st.info("No hyperparameters tuned (baseline model).")
    else:
        st.info("Comparison data not available — run `python -m src.train` to generate metrics.")

    st.markdown("---")
    st.markdown(f"### Diagnostic Plots — {best_model_name}")
    tab_scatter, tab_residual, tab_dist = st.tabs(
        ["Actual vs Predicted", "Residuals", "Prediction Distribution"]
    )

    eval_df = pd.DataFrame({"Actual": y_test, "Predicted": y_pred})
    eval_df["Residual"] = eval_df["Actual"] - eval_df["Predicted"]

    with tab_scatter:
        min_v = float(min(eval_df["Actual"].min(), eval_df["Predicted"].min()))
        max_v = float(max(eval_df["Actual"].max(), eval_df["Predicted"].max()))
        fig_sc = px.scatter(
            eval_df,
            x="Actual",
            y="Predicted",
            opacity=0.55,
            title="Actual vs Predicted Units Sold",
            labels={"Actual": "Actual Units Sold", "Predicted": "Predicted Units Sold"},
            color_discrete_sequence=[BMW_BLUE],
        )
        fig_sc.add_trace(
            go.Scatter(
                x=[min_v, max_v],
                y=[min_v, max_v],
                mode="lines",
                name="Perfect Fit",
                line={"color": COLORBLIND_PALETTE[4], "dash": "dash", "width": 2},
            )
        )
        fig_sc.update_layout(**plotly_base_layout(dark_mode))
        render_plotly_chart(fig_sc, dark_mode=dark_mode)

    with tab_residual:
        fig_res = px.scatter(
            eval_df,
            x="Predicted",
            y="Residual",
            opacity=0.55,
            title="Residual Plot (Actual − Predicted)",
            color_discrete_sequence=[COLORBLIND_PALETTE[1]],
            labels={"Predicted": "Predicted Units Sold", "Residual": "Residual"},
        )
        fig_res.add_hline(y=0, line_dash="dash", line_color="#64748b")
        fig_res.update_layout(**plotly_base_layout(dark_mode))
        render_plotly_chart(fig_res, dark_mode=dark_mode)

    with tab_dist:
        fig_dist = go.Figure()
        fig_dist.add_trace(
            go.Histogram(
                x=eval_df["Actual"],
                name="Actual",
                marker_color=BMW_BLUE,
                opacity=0.7,
                nbinsx=30,
            )
        )
        fig_dist.add_trace(
            go.Histogram(
                x=eval_df["Predicted"],
                name="Predicted",
                marker_color=COLORBLIND_PALETTE[1],
                opacity=0.7,
                nbinsx=30,
            )
        )
        fig_dist.update_layout(
            barmode="overlay",
            title="Distribution: Actual vs Predicted",
            **plotly_base_layout(dark_mode),
        )
        render_plotly_chart(fig_dist, dark_mode=dark_mode)
