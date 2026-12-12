"""
ui/theme.py
===========
Centralized BMW-inspired design tokens, Light/Dark theme CSS injection,
currency formatting, and colourblind-safe Plotly layout helpers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

# ── Design Tokens (8-px spacing grid, BMW brand palette) ──────────────────────
APP_VERSION: str = "2.0.0"

BMW_BLUE: str = "#0066B1"
BMW_DARK: str = "#003D7A"
BMW_NAVY: str = "#09121F"
BMW_ACCENT: str = "#0284C7"
BMW_TEAL: str = "#0EA5E9"
BMW_EMERALD: str = "#16A34A"
BMW_AMBER: str = "#D97706"

# Okabe-Ito inspired colourblind-safe categorical palette anchored on BMW Blue
COLORBLIND_PALETTE: list[str] = [
    "#0066B1",  # BMW Blue
    "#E69F00",  # Amber / Orange
    "#009E73",  # Bluish Green
    "#56B4E9",  # Sky Blue
    "#D55E00",  # Vermilion
    "#CC79A7",  # Reddish Purple
    "#0072B2",  # Deep Blue
    "#F0E442",  # Yellow
]

# Single sequential colourblind-safe scale (light sky -> BMW Blue -> deep navy)
BMW_SEQUENTIAL_SCALE: list[list[Any]] = [
    [0.0, "#BAE6FD"],
    [0.5, "#0284C7"],
    [1.0, "#003D7A"],
]

THEME_TOKENS: dict[str, dict[str, str]] = {
    "light": {
        "bg": "#F8FAFC",
        "surface": "#FFFFFF",
        "surface_alt": "#F1F5F9",
        "border": "#E2E8F0",
        "text": "#0F172A",
        "text_muted": "#475569",
        "accent": "#0066B1",
        "accent_text": "#005596",
        "info_bg": "#F8FAFC",
        "info_text": "#0F172A",
        "warn_bg": "#FFFBEB",
        "warn_text": "#78350F",
        "success_bg": "#F0FDF4",
        "success_text": "#14532D",
        "shadow": "0 2px 10px rgba(15, 23, 42, 0.06)",
    },
    "dark": {
        "bg": "#0B1120",
        "surface": "#111C31",
        "surface_alt": "#16243D",
        "border": "#263652",
        "text": "#F1F5F9",
        "text_muted": "#CBD5E1",
        "accent": "#38BDF8",
        "accent_text": "#7DD3FC",
        "info_bg": "#111C31",
        "info_text": "#E2E8F0",
        "warn_bg": "#2B1F0A",
        "warn_text": "#FDE68A",
        "success_bg": "#0A2618",
        "success_text": "#BBF7D0",
        "shadow": "0 4px 16px rgba(0, 0, 0, 0.35)",
    },
}


def load_css(path: str | Path, dark_mode: bool = False) -> None:
    """Inject base stylesheet plus active Light/Dark theme CSS variables."""
    css_path = Path(path)
    base_css = css_path.read_text(encoding="utf-8") if css_path.is_file() else ""
    tokens = THEME_TOKENS["dark" if dark_mode else "light"]

    override_css = f"""
    :root {{
        --bmw-bg: {tokens['bg']};
        --bmw-surface: {tokens['surface']};
        --bmw-surface-alt: {tokens['surface_alt']};
        --bmw-border: {tokens['border']};
        --bmw-text: {tokens['text']};
        --bmw-text-muted: {tokens['text_muted']};
        --bmw-accent: {tokens['accent']};
        --bmw-accent-text: {tokens['accent_text']};
        --bmw-info-bg: {tokens['info_bg']};
        --bmw-info-text: {tokens['info_text']};
        --bmw-warn-bg: {tokens['warn_bg']};
        --bmw-warn-text: {tokens['warn_text']};
        --bmw-success-bg: {tokens['success_bg']};
        --bmw-success-text: {tokens['success_text']};
        --bmw-shadow: {tokens['shadow']};
        --space-1: 8px;
        --space-2: 16px;
        --space-3: 24px;
        --space-4: 32px;
        --radius-md: 12px;
        --radius-lg: 16px;
    }}
    """

    dark_surface_css = ""
    if dark_mode:
        dark_surface_css = """
        [data-testid="stAppViewContainer"],
        [data-testid="stHeader"],
        .main {
            background-color: var(--bmw-bg) !important;
            color: var(--bmw-text) !important;
        }
        [data-testid="stAppViewContainer"] p,
        [data-testid="stAppViewContainer"] li,
        [data-testid="stAppViewContainer"] label,
        [data-testid="stAppViewContainer"] h1,
        [data-testid="stAppViewContainer"] h2,
        [data-testid="stAppViewContainer"] h3,
        [data-testid="stAppViewContainer"] h4,
        [data-testid="stAppViewContainer"] h5,
        [data-testid="stMetricValue"],
        [data-testid="stMetricLabel"] {
            color: var(--bmw-text) !important;
        }
        [data-testid="stAppViewContainer"] .stCaptionContainer p {
            color: var(--bmw-text-muted) !important;
        }
        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div,
        [data-testid="stNumberInputContainer"] > div,
        [data-testid="stFileUploaderDropzone"] {
            background-color: var(--bmw-surface) !important;
            color: var(--bmw-text) !important;
            border-color: var(--bmw-border) !important;
        }
        [data-baseweb="select"] div,
        [data-baseweb="select"] input,
        [data-baseweb="select"] span,
        [data-baseweb="input"] input,
        [data-testid="stNumberInputContainer"] input {
            color: var(--bmw-text) !important;
        }
        [data-baseweb="select"] svg {
            fill: var(--bmw-text-muted) !important;
        }
        [data-baseweb="popover"] ul,
        [data-baseweb="menu"] {
            background-color: var(--bmw-surface) !important;
            color: var(--bmw-text) !important;
        }
        [data-testid="stExpander"] {
            background-color: var(--bmw-surface) !important;
            border-color: var(--bmw-border) !important;
        }
        """

    st.markdown(f"<style>{base_css}\n{override_css}\n{dark_surface_css}</style>", unsafe_allow_html=True)


def fmt_inr(value: float, decimals: int = 0) -> str:
    """Format a numeric currency value in Indian Rupees (Crores / Lakhs)."""
    if value >= 1_00_00_000:
        return f"₹{value / 1_00_00_000:,.2f} Cr"
    if value >= 1_00_000:
        return f"₹{value / 1_00_000:,.2f} L"
    return f"₹{value:,.{decimals}f}"


def plotly_base_layout(dark_mode: bool = False) -> dict[str, Any]:
    """Return consistent Plotly layout defaults matching the active theme."""
    text_color = "#F1F5F9" if dark_mode else "#0F172A"
    return {
        "plot_bgcolor": "rgba(0,0,0,0)",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": "Inter, sans-serif", "size": 12, "color": text_color},
        "title_font": {"family": "Inter, sans-serif", "size": 15, "color": text_color},
        "margin": {"l": 20, "r": 20, "t": 48, "b": 24},
        "legend": {"bgcolor": "rgba(0,0,0,0)", "font": {"color": text_color}},
    }


def apply_plotly_axes_theme(fig: Any, dark_mode: bool = False) -> Any:
    """Apply theme-consistent axis colors and gridlines without colliding with update_layout."""
    text_color = "#F1F5F9" if dark_mode else "#0F172A"
    grid_color = "rgba(148, 163, 184, 0.16)" if dark_mode else "rgba(15, 23, 42, 0.08)"
    fig.update_xaxes(
        gridcolor=grid_color,
        zerolinecolor=grid_color,
        tickfont={"color": text_color},
        title_font={"color": text_color},
    )
    fig.update_yaxes(
        gridcolor=grid_color,
        zerolinecolor=grid_color,
        tickfont={"color": text_color},
        title_font={"color": text_color},
    )
    return fig
