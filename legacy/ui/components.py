"""
ui/components.py
================
Reusable Streamlit UI components and chart helpers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.prediction import MODEL_NAMES, load_model
from ui.theme import BMW_BLUE, apply_plotly_axes_theme, plotly_base_layout


def kpi_card(label: str, value: str, sub: str = "", delta: str = "") -> str:
    """Render an HTML KPI card with optional subtitle and delta badge."""
    parts = [
        '<div class="kpi-card">',
        f'<div class="kpi-label">{label}</div>',
        f'<div class="kpi-value">{value}</div>',
    ]
    if delta:
        parts.append(f'<div class="kpi-delta">{delta}</div>')
    if sub:
        parts.append(f'<div class="kpi-sub">{sub}</div>')
    parts.append("</div>")
    return "\n".join(parts)


def section_header(title: str, description: str = "") -> None:
    """Render a consistent section header with an optional one-line subtitle."""
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if description:
        st.markdown(f'<p class="section-desc">{description}</p>', unsafe_allow_html=True)


def get_model_choices(best_name: str) -> list[str]:
    """Build display labels for model selector dropdowns."""
    choices = [f"Best Model ({best_name}) [Top Rank]"]
    for idx in range(1, 8):
        mname = MODEL_NAMES.get(idx, f"Model {idx}")
        tag = " (Ensemble)" if idx in (6, 7) else ""
        choices.append(f"Model {idx}: {mname}{tag}")
    return choices


@st.cache_resource(show_spinner=False)
def get_cached_model(model_idx: int, models_dir_str: str) -> Any:
    """Load and cache a specific numbered model artifact in memory."""
    return load_model(model_idx, models_dir=models_dir_str)


def resolve_selected_model(
    selected_str: str,
    default_model: Any,
    default_name: str,
    models_dir: str | Path = "models",
) -> tuple[Any, str]:
    """Load the chosen model from a dropdown string, falling back to default on error."""
    if not selected_str or selected_str.startswith("Best Model"):
        return default_model, default_name
    try:
        model_idx = int(selected_str.split(":")[0].replace("Model", "").strip())
        active_model = get_cached_model(model_idx, str(models_dir))
        active_name = MODEL_NAMES.get(model_idx, f"Model {model_idx}")
        return active_model, active_name
    except Exception as exc:
        st.warning(f"Could not load '{selected_str}': {exc}. Using Best Model.")
        return default_model, default_name


def scatter_with_ols(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    x_label: str,
    color: str = BMW_BLUE,
    dark_mode: bool = False,
) -> go.Figure:
    """
    Create a Plotly scatter plot with a lightweight NumPy OLS trendline
    (eliminating the runtime dependency on statsmodels).
    """
    fig = px.scatter(
        df,
        x=x_col,
        y=y_col,
        opacity=0.55,
        title=title,
        color_discrete_sequence=[color],
        labels={x_col: x_label, y_col: "Units Sold"},
    )
    x_vals = pd.to_numeric(df[x_col], errors="coerce").to_numpy(dtype=float)
    y_vals = pd.to_numeric(df[y_col], errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(x_vals) & np.isfinite(y_vals)
    if mask.sum() >= 2 and np.std(x_vals[mask]) > 0:
        slope, intercept = np.polyfit(x_vals[mask], y_vals[mask], 1)
        x_line = np.array([float(x_vals[mask].min()), float(x_vals[mask].max())])
        y_line = slope * x_line + intercept
        fig.add_trace(
            go.Scatter(
                x=x_line,
                y=y_line,
                mode="lines",
                name="OLS Trend",
                line={"color": "#d97706", "width": 2.5},
            )
        )
    fig.update_layout(**plotly_base_layout(dark_mode=dark_mode), showlegend=False)
    apply_plotly_axes_theme(fig, dark_mode=dark_mode)
    return fig


def render_plotly_chart(fig: go.Figure, dark_mode: bool = False) -> None:
    """Apply active axis theme and render a responsive Plotly chart without warnings."""
    apply_plotly_axes_theme(fig, dark_mode=dark_mode)
    st.plotly_chart(
        fig,
        theme=None,
        config={"displayModeBar": "hover", "responsive": True},
    )
