"""
ui/pages/dashboard.py
=====================
Executive Dashboard page with interactive Year, City, and Model filters
driving all KPIs, top/bottom breakdowns, trends, scatter plots, and CSV export.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from ui.components import kpi_card, render_plotly_chart, scatter_with_ols, section_header
from ui.theme import (
    BMW_BLUE,
    BMW_DARK,
    BMW_SEQUENTIAL_SCALE,
    COLORBLIND_PALETTE,
    fmt_inr,
    plotly_base_layout,
)


def render(default_df: pd.DataFrame, dark_mode: bool = False) -> None:
    """Render the interactive Executive Dashboard page."""
    section_header(
        "Executive Overview",
        "Filter historical BMW India sales (2022–2025) by year, city, and model across all KPIs and charts.",
    )

    # ── Interactive Filters ──────────────────────────────────────────────────
    years_all = sorted(default_df["Year"].dropna().astype(int).unique().tolist())
    models_all = sorted(default_df["Model"].dropna().astype(str).unique().tolist())
    cities_all = sorted(default_df["City"].dropna().astype(str).unique().tolist())

    f1, f2, f3 = st.columns(3)
    sel_years = f1.multiselect(
        "Filter by Year",
        years_all,
        default=years_all,
        help="Restrict dashboard metrics and charts to selected years.",
    )
    sel_models = f2.multiselect(
        "Filter by BMW Model",
        models_all,
        default=[],
        help="Leave blank to include all 20 BMW models.",
    )
    sel_cities = f3.multiselect(
        "Filter by City",
        cities_all,
        default=[],
        help="Leave blank to include all 25 Indian dealership cities.",
    )

    df = default_df.copy()
    if sel_years:
        df = df[df["Year"].isin(sel_years)]
    else:
        df = df.iloc[0:0]
    if sel_models:
        df = df[df["Model"].isin(sel_models)]
    if sel_cities:
        df = df[df["City"].isin(sel_cities)]

    if df.empty:
        st.warning("No records match the active filter selection. Select at least one year or clear filters.")
        return

    is_filtered = len(df) < len(default_df)
    full_avg_price = float(default_df["Price"].mean())
    full_avg_units = float(default_df["Units_Sold"].mean())

    # ── KPI Row 1 ────────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(
        kpi_card(
            "Filtered Records" if is_filtered else "Total Records",
            f"{len(df):,}",
            f"{len(df) / len(default_df) * 100:.1f}% of dataset" if is_filtered else "2022–2025 full dataset",
        ),
        unsafe_allow_html=True,
    )
    avg_price = float(df["Price"].mean())
    c2.markdown(
        kpi_card(
            "Average Price",
            fmt_inr(avg_price),
            delta=f"{fmt_inr(abs(avg_price - full_avg_price))} {'above' if avg_price >= full_avg_price else 'below'} baseline"
            if is_filtered
            else "",
        ),
        unsafe_allow_html=True,
    )
    c3.markdown(
        kpi_card(
            "Total Units Sold",
            f"{int(df['Units_Sold'].sum()):,}",
            f"across {df['Model'].nunique()} model(s) · {df['City'].nunique()} city(s)",
        ),
        unsafe_allow_html=True,
    )
    avg_units = float(df["Units_Sold"].mean())
    c4.markdown(
        kpi_card(
            "Avg Units / Record",
            f"{avg_units:.1f}",
            delta=f"{avg_units - full_avg_units:+.1f} vs baseline" if is_filtered else "",
        ),
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── KPI Row 2 + Export ───────────────────────────────────────────────────
    c5, c6, c7 = st.columns(3)
    c5.markdown(
        kpi_card("Total Marketing Spend", fmt_inr(float(df["Marketing_Spend"].sum()))),
        unsafe_allow_html=True,
    )
    c6.markdown(
        kpi_card("Total Showroom Visitors", f"{int(df['Showroom_Visitors'].sum()):,}"),
        unsafe_allow_html=True,
    )
    c7.markdown(
        kpi_card("Total Test Drive Bookings", f"{int(df['Test_Drive_Bookings'].sum()):,}"),
        unsafe_allow_html=True,
    )

    st.download_button(
        "Download Filtered Dataset CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="bmw_sales_filtered.csv",
        mime="text/csv",
    )

    st.markdown("---")

    # ── Chart Tabs ───────────────────────────────────────────────────────────
    tab_model, tab_city, tab_year, tab_corr = st.tabs(
        ["Models (Top & Bottom)", "Cities (Top & Bottom)", "Yearly Trend", "Drivers & Correlations"]
    )

    with tab_model:
        model_sales = (
            df.groupby("Model")["Units_Sold"]
            .sum()
            .reset_index()
            .sort_values("Units_Sold", ascending=True)
        )
        fig = px.bar(
            model_sales,
            x="Units_Sold",
            y="Model",
            orientation="h",
            title="Total Sales by BMW Model",
            color="Units_Sold",
            color_continuous_scale=BMW_SEQUENTIAL_SCALE,
            labels={"Units_Sold": "Units Sold", "Model": "Model"},
        )
        fig.update_layout(**plotly_base_layout(dark_mode), coloraxis_showscale=False)
        render_plotly_chart(fig, dark_mode=dark_mode)
        st.caption("Horizontal bar chart ranking total BMW units sold across models in the active filter scope.")

        if len(model_sales) >= 4:
            tm1, tm2 = st.columns(2)
            with tm1:
                st.markdown("**Top 5 Models (Units Sold)**")
                st.dataframe(
                    model_sales.sort_values("Units_Sold", ascending=False).head(5),
                    width="stretch",
                    hide_index=True,
                )
            with tm2:
                st.markdown("**Bottom 5 Models (Units Sold)**")
                st.dataframe(
                    model_sales.sort_values("Units_Sold", ascending=True).head(5),
                    width="stretch",
                    hide_index=True,
                )

    with tab_city:
        city_sales = (
            df.groupby("City")["Units_Sold"]
            .sum()
            .reset_index()
            .sort_values("Units_Sold", ascending=False)
        )
        fig2 = px.bar(
            city_sales,
            x="City",
            y="Units_Sold",
            title="Total Sales by City",
            color="Units_Sold",
            color_continuous_scale=BMW_SEQUENTIAL_SCALE,
            labels={"Units_Sold": "Units Sold"},
        )
        fig2.update_layout(
            **plotly_base_layout(dark_mode),
            coloraxis_showscale=False,
            xaxis_tickangle=-35,
        )
        render_plotly_chart(fig2, dark_mode=dark_mode)
        st.caption("Bar chart comparing cumulative dealership units sold across Indian cities.")

        if len(city_sales) >= 4:
            tc1, tc2 = st.columns(2)
            with tc1:
                st.markdown("**Top 5 Cities (Units Sold)**")
                st.dataframe(city_sales.head(5), width="stretch", hide_index=True)
            with tc2:
                st.markdown("**Bottom 5 Cities (Units Sold)**")
                st.dataframe(
                    city_sales.sort_values("Units_Sold", ascending=True).head(5),
                    width="stretch",
                    hide_index=True,
                )

    with tab_year:
        cc1, cc2 = st.columns(2)
        with cc1:
            year_sales = df.groupby("Year")["Units_Sold"].sum().reset_index()
            fig3 = px.line(
                year_sales,
                x="Year",
                y="Units_Sold",
                markers=True,
                title="Annual Sales Trend",
                labels={"Units_Sold": "Total Units Sold"},
            )
            fig3.update_traces(
                line_color=BMW_BLUE,
                line_width=3,
                marker={"size": 9, "color": BMW_DARK},
            )
            fig3.update_xaxes(dtick=1)
            fig3.update_layout(**plotly_base_layout(dark_mode))
            render_plotly_chart(fig3, dark_mode=dark_mode)
            st.caption("Total annual units sold across selected years.")

        with cc2:
            year_model = df.groupby(["Year", "Model"])["Units_Sold"].sum().reset_index()
            fig4 = px.line(
                year_model,
                x="Year",
                y="Units_Sold",
                color="Model",
                markers=True,
                title="Sales by Model Over Years",
                color_discrete_sequence=COLORBLIND_PALETTE,
                labels={"Units_Sold": "Units Sold"},
            )
            fig4.update_xaxes(dtick=1)
            fig4.update_layout(**plotly_base_layout(dark_mode))
            render_plotly_chart(fig4, dark_mode=dark_mode)
            st.caption("Model-level annual trajectories using a colourblind-safe palette.")

    with tab_corr:
        sample_df = df.sample(min(1500, len(df)), random_state=42)
        ca, cb, cc = st.columns(3)

        with ca:
            fig5 = scatter_with_ols(
                sample_df,
                "Marketing_Spend",
                "Units_Sold",
                "Marketing Spend vs Units Sold",
                "Marketing Spend (₹)",
                color=COLORBLIND_PALETTE[0],
                dark_mode=dark_mode,
            )
            render_plotly_chart(fig5, dark_mode=dark_mode)
            st.caption("Scatter + OLS fit: higher marketing spend associates positively with sales.")

        with cb:
            fig6 = scatter_with_ols(
                sample_df,
                "Showroom_Visitors",
                "Units_Sold",
                "Showroom Visitors vs Units Sold",
                "Showroom Visitors",
                color=COLORBLIND_PALETTE[2],
                dark_mode=dark_mode,
            )
            render_plotly_chart(fig6, dark_mode=dark_mode)
            st.caption("Scatter + OLS fit: showroom visitors co-move strongly as a demand indicator.")

        with cc:
            fig7 = scatter_with_ols(
                sample_df,
                "Test_Drive_Bookings",
                "Units_Sold",
                "Test Drive Bookings vs Units Sold",
                "Test Drive Bookings",
                color=COLORBLIND_PALETTE[3],
                dark_mode=dark_mode,
            )
            render_plotly_chart(fig7, dark_mode=dark_mode)
            st.caption("Scatter + OLS fit: test-drive bookings track concurrent buyer demand.")
