from __future__ import annotations

import calendar
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils import ui
from utils.data_loader import (
    RESOURCE_ORDER,
    get_available_heights,
    get_data_quality,
)

ui.configure_page("Overview", "🌬️")
df = ui.load_data_or_stop()
quality = get_data_quality(df)
heights = get_available_heights(df)

if df.empty or not heights:
    st.error("No usable wind observations were found in the dataset.")
    st.stop()

with st.sidebar:
    st.markdown("### Overview controls")
    selected_height = st.selectbox(
        "Wind speed measurement height",
        heights,
        index=heights.index("50m") if "50m" in heights else 0,
        key="home_height",
        help="50 m is closest to the hub heights commonly used in this dashboard.",
    )
    top_n = st.slider("Locations shown in ranking", 5, 20, 10, key="home_top_n")
    st.divider()
    st.caption(
        "Data source: NASA POWER daily point data, processed for Indian locations. "
        "Use the page links below the charts to explore the full dataset."
    )

speed_col = f"wind_speed_{selected_height}"
speed_series = pd.to_numeric(df[speed_col], errors="coerce")
wpd_col = f"wind_power_density_{selected_height}"
if wpd_col in df.columns:
    wpd_series = pd.to_numeric(df[wpd_col], errors="coerce")
else:
    wpd_series = 0.5 * df["air_density"] * speed_series ** 3

ui.hero(
    "Wind energy feasibility dashboard",
    (
        f"Explore wind resources across {quality['cities']} Indian locations using "
        f"{quality['rows']:,} daily observations from NASA POWER "
        f"({quality['start']:%d %b %Y} – {quality['end']:%d %b %Y}). Compare locations, "
        "estimate wind-farm output, and inspect statistical forecasts."
    ),
    "NASA POWER · Daily wind resource data",
)

mean_speed = float(speed_series.mean())
mean_wpd = float(wpd_series.mean())
ui.metric_cards(
    [
        {"label": "Locations", "value": f"{quality['cities']:,}", "help": "Unique locations in the dataset."},
        {"label": "Daily records", "value": f"{quality['rows']:,}", "help": "Validated location-date rows loaded after cleaning."},
        {"label": "Coverage", "value": f"{quality['start']:%Y}–{quality['end']:%Y}", "help": f"{quality['start']:%d %b %Y} to {quality['end']:%d %b %Y}."},
        {"label": f"Mean wind speed ({selected_height})", "value": f"{mean_speed:.2f} m/s", "help": "Arithmetic mean of daily mean wind speed across all loaded records."},
    ]
)
ui.caption(
    f"Mean power density at {selected_height}: {mean_wpd:.1f} W/m² · "
    f"completeness: {quality['completeness_pct']:.2f}% · "
    f"{quality['duplicates']} duplicate location-date rows · "
    f"{quality['short_cities']} locations have fewer than 365 daily records "
    f"(per-location coverage {quality['min_rows_per_city']}–{quality['max_rows_per_city']} days)."
)

city_stats = (
    df.groupby("location", observed=True)
    .agg(avg_speed=(speed_col, "mean"), records=("date", "size"))
    .reset_index()
)
if wpd_col in df.columns:
    city_stats["avg_wpd"] = (
        df.groupby("location", observed=True)[wpd_col].mean().reindex(city_stats["location"]).to_numpy()
    )
else:
    city_stats["avg_wpd"] = (
        wpd_series.groupby(df["location"], observed=True).mean().reindex(city_stats["location"]).to_numpy()
    )

windiest = city_stats.loc[city_stats["avg_speed"].idxmax()]
season_means = (
    df.groupby("season", observed=True)[speed_col]
    .mean()
    .reindex([s for s in ui.SEASON_ORDER if s in df["season"].dropna().unique()])
    .dropna()
)
strongest_season = season_means.idxmax() if not season_means.empty else "—"
strongest_season_value = float(season_means.max()) if not season_means.empty else float("nan")

class_col = f"wind_resource_class_{selected_height}"
if class_col not in df.columns:
    class_col = "wind_resource_class_50m" if "wind_resource_class_50m" in df.columns else "wind_resource_class_10m"
class_counts = df[class_col].dropna().value_counts().reindex(RESOURCE_ORDER).fillna(0).astype(int)
fair_or_better = class_counts[["Fair", "Good", "Excellent", "Outstanding"]].sum()
fair_share = fair_or_better / max(1, int(class_counts.sum())) * 100

ui.section_title("Key findings from the loaded data")
ui.metric_cards(
    [
        {
            "label": f"Windiest location ({selected_height})",
            "value": str(windiest["location"]),
            "help": f"Mean wind speed: {windiest['avg_speed']:.2f} m/s · mean power density: {windiest['avg_wpd']:.1f} W/m² · {int(windiest['records']):,} daily records.",
        },
        {
            "label": f"Strongest season ({selected_height})",
            "value": str(strongest_season),
            "help": f"Seasonal mean wind speed: {strongest_season_value:.2f} m/s across all loaded records at this height.",
        },
        {
            "label": "Fair-or-better days",
            "value": f"{fair_share:.1f}%",
            "help": f"Share of daily records classified Fair, Good, Excellent or Outstanding using {class_col}.",
        },
    ]
)

ranking = city_stats.nlargest(top_n, "avg_speed").sort_values("avg_speed")
fig_rank = go.Figure(
    go.Bar(
        x=ranking["avg_speed"],
        y=ranking["location"],
        orientation="h",
        marker=dict(
            color=ui.sequential_colors(ranking["avg_wpd"]),
            line=dict(width=0),
        ),
        text=[f"{v:.2f} m/s" for v in ranking["avg_speed"]],
        textposition="outside",
        cliponaxis=False,
        hovertemplate="%{y}<br>Mean wind speed: %{x:.2f} m/s<br>Mean power density: %{customdata:.1f} W/m²<extra></extra>",
        customdata=ranking["avg_wpd"],
        name=f"Mean speed at {selected_height}",
    )
)
fig_rank.update_layout(
    xaxis_title=f"Mean wind speed at {selected_height} (m/s)",
    xaxis=dict(range=[0, float(ranking["avg_speed"].max()) * 1.22]),
)
ui.style_figure(fig_rank, height=max(340, top_n * 32 + 120), legend=False, hovermode="closest")
fig_rank.update_yaxes(automargin=True)
fig_rank.update_layout(margin=dict(l=10, r=24, t=20, b=44))
ui.section_title(f"Windiest locations · average speed at {selected_height}")
ui.plotly_chart(fig_rank, key="home_ranking")
ui.caption(
    f"Ranked by mean daily wind speed across the loaded record. Bar colour follows mean wind power density at {selected_height} "
    "(teal = lower → yellow = higher); hover for exact values."
)

left_col, right_col = st.columns([1.05, 1.0], gap="large")

with left_col:
    ui.section_title("Resource class distribution")
    non_zero = class_counts[class_counts > 0]
    if non_zero.empty:
        st.info("No resource class values are available for this dataset.")
    else:
        colors = [ui.RESOURCE_COLORS.get(label, ui.PALETTE["slate"]) for label in non_zero.index]
        total_records = float(non_zero.sum())
        legend_labels = [
            f"{label} — {count / total_records * 100:.1f}%"
            for label, count in non_zero.items()
        ]
        fig_pie = go.Figure(
            go.Pie(
                labels=legend_labels,
                values=non_zero.values.tolist(),
                hole=0.62,
                sort=False,
                direction="clockwise",
                marker=dict(colors=colors, line=dict(color="#0b1120", width=2)),
                textinfo="none",
                textfont=dict(color="#f8fafc", size=12),
                hovertemplate="%{label}<br>%{value:,} daily records<extra></extra>",
            )
        )
        fig_pie.update_layout(
            annotations=[
                dict(
                    text=f"{int(non_zero.sum()):,}<br><span style='font-size:12px'>daily records</span>",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    font=dict(size=15, color="#e2e8f0"),
                )
            ]
        )
        ui.style_figure(fig_pie, height=400, legend=True, hovermode="closest")
        fig_pie.update_layout(
            legend=dict(
                orientation="h", y=-0.18, x=0.5, xanchor="center",
                bgcolor="rgba(0,0,0,0)", traceorder="normal",
            ),
            margin=dict(l=10, r=10, t=20, b=68),
        )
        ui.plotly_chart(fig_pie, key="home_resource_mix")
        source_note = (
            f"Resource classes are taken from {class_col}."
            if class_col == f"wind_resource_class_{selected_height}"
            else f"Resource classes are defined for 10 m and 50 m only; showing {class_col} for the {selected_height} selection."
        )
        ui.caption(source_note + " Thresholds are listed in the methodology section below.")

with right_col:
    ui.section_title("Average monthly pattern")
    monthly = df.groupby("month", observed=True).agg(avg_speed=(speed_col, "mean"))
    if wpd_col in df.columns:
        monthly["avg_wpd"] = df.groupby("month", observed=True)[wpd_col].mean()
    else:
        monthly["avg_wpd"] = wpd_series.groupby(df["month"], observed=True).mean()
    monthly = monthly.reindex(range(1, 13)).reset_index()
    monthly["month_label"] = [calendar.month_abbr[int(m)] for m in monthly["month"]]

    fig_month = make_subplots(specs=[[{"secondary_y": True}]])
    fig_month.add_trace(
        go.Bar(
            x=monthly["month_label"],
            y=monthly["avg_wpd"],
            name="Power density (W/m²)",
            marker=dict(color="rgba(245, 158, 11, 0.72)", line=dict(width=0)),
            hovertemplate="%{x}: %{y:.1f} W/m²<extra></extra>",
        ),
        secondary_y=True,
    )
    fig_month.add_trace(
        go.Scatter(
            x=monthly["month_label"],
            y=monthly["avg_speed"],
            name="Wind speed (m/s)",
            mode="lines+markers",
            line=dict(color=ui.PALETTE["teal"], width=2.6),
            marker=dict(size=6),
            hovertemplate="%{x}: %{y:.2f} m/s<extra></extra>",
        ),
        secondary_y=False,
    )
    fig_month.update_yaxes(title_text=f"Wind speed at {selected_height} (m/s)", secondary_y=False)
    fig_month.update_yaxes(title_text="Power density (W/m²)", secondary_y=True, showgrid=False)
    fig_month.update_xaxes(title_text="Month")
    ui.style_figure(fig_month, height=390, legend=True, hovermode="x unified")
    fig_month.update_yaxes(title_text=f"Wind speed at {selected_height} (m/s)", secondary_y=False, nticks=5, title_standoff=8)
    fig_month.update_yaxes(title_text="Power density (W/m²)", secondary_y=True, showgrid=False, nticks=5, tickformat=".0f", title_standoff=8)
    fig_month.update_xaxes(
        title_text="Month", title_standoff=10,
        tickmode="array",
        tickvals=monthly["month_label"].tolist()[::2],
        ticktext=monthly["month_label"].tolist()[::2],
        tickangle=0,
    )
    ui.plotly_chart(fig_month, key="home_monthly_pattern")
    ui.caption("Monthly averages across all loaded years. These describe the historical record, not a forecast.")

heatmap_cities = city_stats.nlargest(min(15, len(city_stats)), "avg_wpd")["location"].tolist()
season_subset = df[df["location"].isin(heatmap_cities)]
season_order = [s for s in ui.SEASON_ORDER if s in season_subset["season"].dropna().unique()]
if season_order:
    pivot = (
        season_subset.pivot_table(
            index="location", columns="season", values=speed_col, aggfunc="mean"
        )
        .reindex(index=heatmap_cities, columns=season_order)
    )
    heat_values = pivot.to_numpy(dtype=float)
    heat_text = [
        [f"{value:.2f}" if np.isfinite(value) else "—" for value in row]
        for row in heat_values
    ]
    fig_heat = go.Figure(
        go.Heatmap(
            z=heat_values,
            x=pivot.columns.tolist(),
            y=pivot.index.tolist(),
            colorscale=[[0.0, "#0b1120"], [0.5, "#115e59"], [1.0, "#0f766e"]],
            colorbar=dict(title=dict(text=f"m/s at {selected_height}", font=dict(size=11)), thickness=12, tickformat=".1f"),
            text=heat_text,
            texttemplate="%{text}",
            textfont=dict(size=11, color="#f8fafc"),
            hovertemplate="%{y}<br>%{x}: %{z:.2f} m/s<extra></extra>",
            xgap=2,
            ygap=2,
        )
    )
    fig_heat.update_xaxes(title_text="Season")
    fig_heat.update_yaxes(autorange="reversed", automargin=True)
    ui.style_figure(fig_heat, height=max(340, 30 * len(heatmap_cities) + 130), legend=False, hovermode="closest")
    fig_heat.update_yaxes(autorange="reversed", automargin=True)
    fig_heat.update_layout(margin=dict(l=10, r=20, t=20, b=30))
    ui.section_title(f"Seasonal wind-speed profile · top {len(heatmap_cities)} locations by mean power density")
    ui.plotly_chart(fig_heat, key="home_seasonal_heatmap")
    ui.caption(
        f"Mean wind speed at {selected_height} by season. Seasons: Winter = Dec–Feb, Spring = Mar–May, "
        "Summer = Jun–Aug, Autumn = Sep–Nov."
    )

ui.section_title("Continue exploring")
nav_cols = st.columns(3, gap="medium")
with nav_cols[0]:
    with st.container(border=True, height=235):
        st.markdown("**Wind analytics**")
        st.caption("Filter by location, year, season and height. Explore distributions, wind roses, operating status and exports.")
        st.page_link("pages/01_Wind_Analytics.py", label="Open wind analytics →", width="stretch")
with nav_cols[1]:
    with st.container(border=True, height=235):
        st.markdown("**Energy production**")
        st.caption("Estimate annual energy, capacity factor and monthly output with an explicit turbine model and optional losses.")
        st.page_link("pages/02_Energy_Production.py", label="Open energy production →", width="stretch")
with nav_cols[2]:
    with st.container(border=True, height=235):
        st.markdown("**SARIMA forecasting**")
        st.caption("Fit a seasonal ARIMA model to monthly wind data with 95% confidence intervals and holdout error metrics.")
        st.page_link("pages/03_SARIMA_Forecasting.py", label="Open SARIMA forecasting →", width="stretch")

with st.expander("Data, definitions and limitations", expanded=False):
    st.markdown(
        f"""
        **Dataset.** `{quality['rows']:,}` daily location-date records for **{quality['cities']} locations**,
        covering **{quality['start']:%d %b %Y} – {quality['end']:%d %b %Y}**.
        The processed dataset derives from **NASA POWER daily point data** (2 m, 10 m and 50 m wind speeds,
        wind direction, temperature, surface pressure and related variables). Location history lengths vary:
        this copy contains {quality['min_rows_per_city']:,}–{quality['max_rows_per_city']:,} days per location,
        with {quality['short_cities']} locations below 365 days.

        **Power density.** `WPD = 0.5 × ρ × v³` (W/m²), where `ρ` is air density in kg/m³ and `v` is wind
        speed in m/s. The dataset's `wind_power_density_10m` and `wind_power_density_50m` columns follow this
        equation.

        **Resource classes.** Daily classes in the dataset use both wind speed and power density:
        Excellent ≥ 7.0 m/s and ≥ 500 W/m²; Good ≥ 6.0 m/s and ≥ 300 W/m²; Fair ≥ 5.0 m/s and ≥ 200 W/m²;
        Marginal ≥ 4.0 m/s; Poor < 4.0 m/s. (An Outstanding band is reserved for any extended dataset but is
        absent in this data.)

        **Turbine operating status.** `Operating`: 3–25 m/s; `Below cut-in`: < 3 m/s; `Above cut-out`: > 25 m/s.

        **Scope.** This is a screening and teaching tool based on daily mean values. It is **not** a bankable
        wind resource assessment: bankable estimates require on-site mast/LiDAR measurements, long-term
        correlation, terrain and wake modelling, electrical losses, grid constraints and manufacturer power
        curves. Energy estimates use a simplified illustrative turbine model and are clearly labelled as such.
        """
    )

ui.render_footer("NASA POWER daily data · Overview")
