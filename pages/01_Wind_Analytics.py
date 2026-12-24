from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils import ui
from utils.data_loader import (
    TURBINE_STATUS_ORDER,
    export_dataframe,
    get_available_heights,
    get_available_years,
    get_location_list,
    speed_column,
)

ui.configure_page("Wind Analytics", "📊")
df = ui.load_data_or_stop()
cities = get_location_list(df)
heights = get_available_heights(df)
years = get_available_years(df)
available_seasons = [s for s in ui.SEASON_ORDER if s in df["season"].dropna().unique()]

if df.empty or not cities or not heights:
    st.error("The dataset does not contain usable observations for analytics.")
    st.stop()

with st.sidebar:
    st.markdown("### Analysis filters")
    mode = st.radio("Location mode", ["Single location", "Compare locations"], key="analytics_mode")
    if mode == "Single location":
        selected_locations = [
            st.selectbox(
                "Location",
                cities,
                index=cities.index("Silchar") if "Silchar" in cities else 0,
                key="analytics_single_loc",
            )
        ]
    else:
        default_multi = cities[:2]
        selected_locations = st.multiselect(
            "Locations (up to 6)",
            cities,
            default=default_multi,
            max_selections=6,
            placeholder="Select locations",
            key="analytics_multi_loc",
        )

    selected_height = st.selectbox(
        "Wind speed height",
        heights,
        index=heights.index("50m") if "50m" in heights else 0,
        key="analytics_height",
    )
    speed_stat = st.selectbox(
        "Speed statistic",
        ["Average", "Maximum", "Minimum"],
        key="analytics_stat",
        help="Average uses the daily mean column; Maximum/Minimum use the corresponding daily extreme columns.",
    )
    period_choice = st.selectbox(
        "Period",
        ["All years"] + [str(y) for y in sorted(years, reverse=True)],
        key="analytics_period",
    )
    season_choice = st.multiselect(
        "Season filter",
        available_seasons,
        default=[],
        placeholder="All seasons",
        key="analytics_seasons",
    )
    st.divider()
    st.caption("All charts and exports respond to these filters. The overview page uses the full dataset.")

if not selected_locations:
    st.info("Select at least one location in the sidebar to begin.")
    st.stop()

speed_col = speed_column(selected_height, speed_stat)
base_speed_col = f"wind_speed_{selected_height}"
wpd_col = f"wind_power_density_{selected_height}"
if speed_col not in df.columns or base_speed_col not in df.columns:
    st.error(f"Column `{speed_col}` is not available in this dataset.")
    st.stop()

filtered = df[df["location"].isin(selected_locations)].copy()
if period_choice != "All years":
    filtered = filtered[filtered["year"] == int(period_choice)]
if season_choice:
    filtered = filtered[filtered["season"].isin(season_choice)]

if filtered.empty:
    st.warning("No records match the current filters. Try another year, season or location.")
    st.stop()

selected_speed = pd.to_numeric(filtered[speed_col], errors="coerce")
filtered["_wpd"] = (
    pd.to_numeric(filtered[wpd_col], errors="coerce")
    if wpd_col in filtered.columns
    else 0.5 * pd.to_numeric(filtered["air_density"], errors="coerce") * pd.to_numeric(filtered[base_speed_col], errors="coerce") ** 3
)

period_label = period_choice if period_choice != "All years" else f"{int(filtered['date'].min().year)}–{int(filtered['date'].max().year)}"
season_label = ", ".join(season_choice) if season_choice else "all seasons"
location_label = selected_locations[0] if len(selected_locations) == 1 else f"{len(selected_locations)} locations"

ui.hero(
    "Wind analytics",
    (
        f"{location_label} · {speed_stat.lower()} wind speed at {selected_height} · {period_label} · {season_label}. "
        f"Filtered to {len(filtered):,} daily records from {filtered['date'].min():%d %b %Y} to {filtered['date'].max():%d %b %Y}."
    ),
    "Explore · Compare · Export",
)

mean_speed = float(selected_speed.mean())
mean_wpd = float(filtered["_wpd"].mean())
op_col = f"turbine_operational_{selected_height}"
op_share = float((filtered[op_col] == "Operating").mean() * 100) if op_col in filtered.columns else float("nan")

city_speed_means = (
    filtered.groupby("location", observed=True)[speed_col].mean().reindex(selected_locations).dropna()
)
if len(selected_locations) == 1:
    ui.metric_cards(
        [
            {"label": f"{speed_stat} speed ({selected_height})", "value": f"{mean_speed:.2f} m/s", "help": f"Mean of {speed_col} over the filtered period."},
            {"label": f"Power density ({selected_height})", "value": f"{mean_wpd:.1f} W/m²", "help": "Mean of ½ρv³ for the filtered records (daily means)."},
            {"label": "Operating share", "value": "—" if np.isnan(op_share) else f"{op_share:.1f}%", "help": "Share of filtered days marked Operating in the dataset (3–25 m/s)."},
            {"label": "Filtered records", "value": f"{len(filtered):,}", "help": "Number of location-date rows after sidebar filters."},
        ]
    )
else:
    windiest_label = city_speed_means.idxmax() if not city_speed_means.empty else "—"
    ui.metric_cards(
        [
            {"label": "Locations", "value": str(len(selected_locations)), "help": "Locations selected in the sidebar."},
            {"label": f"{speed_stat} speed ({selected_height})", "value": f"{mean_speed:.2f} m/s", "help": "Mean across all filtered records for the selected locations."},
            {"label": "Windiest selected", "value": str(windiest_label), "help": "Highest mean wind speed among the selected locations for the applied filters."},
            {"label": "Operating share", "value": "—" if np.isnan(op_share) else f"{op_share:.1f}%", "help": "Share of filtered days marked Operating (3–25 m/s)."},
        ]
    )
ui.caption(
    f"{len(filtered):,} filtered daily records · speed column: {speed_col} · "
    f"power density: {wpd_col if wpd_col in df.columns else 'computed as ½ρv³'} · operating status: {op_col}."
)

tab_ts, tab_dist, tab_rose, tab_data = st.tabs(
    ["Time series", "Distributions", "Wind rose & ops", "Data & export"]
)

# ---------------------------------------------------------------- Time series
with tab_ts:
    ui.section_title("Wind speed over time")
    if len(selected_locations) == 1:
        ts = (
            filtered[["date", speed_col]]
            .dropna()
            .sort_values("date")
            .drop_duplicates(subset=["date"], keep="last")
        )
        rolling = ts.set_index("date")[speed_col].astype(float).rolling("30D", min_periods=7).mean()
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=ts["date"],
                y=ts[speed_col],
                mode="lines",
                name=f"Daily {speed_stat.lower()}",
                line=dict(color=ui.PALETTE["sky"], width=1.1),
                opacity=0.55,
                hovertemplate="%{x|%d %b %Y}: %{y:.2f} m/s<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=rolling.index,
                y=rolling.values,
                mode="lines",
                name="30-day rolling mean",
                line=dict(color=ui.PALETTE["teal"], width=2.6),
                hovertemplate="%{x|%d %b %Y}: %{y:.2f} m/s<extra></extra>",
            )
        )
        fig.update_layout(
            xaxis_title="Date",
            yaxis_title=f"{speed_stat} wind speed at {selected_height} (m/s)",
        )
        ui.style_figure(fig, height=430, legend=True, hovermode="x unified")
        fig.update_xaxes(tickformat="%b %Y")
        ui.plotly_chart(fig, key="analytics_ts_single")
        ui.caption(
            f"{selected_locations[0]} · {len(ts):,} daily observations. The 30-day rolling mean highlights the broader pattern; "
            "daily values are daily means (or daily extremes for Maximum/Minimum)."
        )
    else:
        granularity = st.radio(
            "Time resolution",
            ["Monthly mean (recommended)", "Daily values"],
            horizontal=True,
            key="analytics_granularity",
        )
        ts = filtered[["date", "location", speed_col]].dropna().copy()
        if granularity.startswith("Monthly"):
            ts["period"] = ts["date"].dt.to_period("M").dt.to_timestamp()
            agg = ts.groupby(["period", "location"], observed=True)[speed_col].mean().reset_index()
            period_axis = "Month"
        else:
            ts["period"] = ts["date"]
            agg = ts.groupby(["period", "location"], observed=True)[speed_col].mean().reset_index()
            period_axis = "Date"
        fig = go.Figure()
        for i, loc in enumerate(selected_locations):
            sub = agg[agg["location"] == loc].sort_values("period")
            if sub.empty:
                continue
            fig.add_trace(
                go.Scatter(
                    x=sub["period"],
                    y=sub[speed_col],
                    mode="lines+markers" if granularity.startswith("Monthly") else "lines",
                    name=loc,
                    line=dict(color=ui.SERIES_COLORS[i % len(ui.SERIES_COLORS)], width=2.2),
                    marker=dict(size=4),
                    hovertemplate=f"{loc}<br>%{{x|%b %Y}}: %{{y:.2f}} m/s<extra></extra>",
                )
            )
        fig.update_layout(xaxis_title=period_axis, yaxis_title=f"Mean {speed_stat.lower()} wind speed at {selected_height} (m/s)")
        ui.style_figure(fig, height=430, legend=True, hovermode="x unified")
        if len(selected_locations) > 3:
            fig.update_layout(margin=dict(t=72))
        fig.update_xaxes(tickformat="%b %Y")
        ui.plotly_chart(fig, key="analytics_ts_multi")
        ui.caption(
            f"{len(selected_locations)} locations · {len(agg):,} aggregated points shown. "
            "Daily values can be dense for multi-year selections; monthly means make cross-location patterns easier to compare."
        )

# ---------------------------------------------- Distributions & seasonality
with tab_dist:
    ui.section_title("Distribution and variability")
    hist_col, box_col = st.columns(2, gap="large")
    with hist_col:
        fig_hist = go.Figure()
        if len(selected_locations) == 1:
            data = filtered[speed_col].dropna()
            fig_hist.add_trace(
                go.Histogram(
                    x=data,
                    nbinsx=36,
                    name=selected_locations[0],
                    marker=dict(color="rgba(45, 212, 191, 0.72)", line=dict(color="#0b1120", width=0.5)),
                    hovertemplate="%{x:.1f} m/s: %{y} days<extra></extra>",
                )
            )
            if not data.empty:
                fig_hist.add_vline(x=float(data.mean()), line=dict(color=ui.PALETTE["amber"], width=2, dash="dash"))
                fig_hist.add_vline(x=float(data.median()), line=dict(color=ui.PALETTE["sky"], width=1.5, dash="dot"))
                fig_hist.add_annotation(
                    xref="paper", yref="paper", x=0.98, y=0.98, xanchor="right", yanchor="top", showarrow=False,
                    text=f"Mean {data.mean():.2f} m/s · Median {data.median():.2f} m/s",
                    font=dict(size=11, color="#e2e8f0"),
                    bgcolor="rgba(15,23,42,0.72)", bordercolor=ui.PALETTE["border"], borderpad=4,
                )
        else:
            for i, loc in enumerate(selected_locations):
                data = filtered.loc[filtered["location"] == loc, speed_col].dropna()
                if data.empty:
                    continue
                fig_hist.add_trace(
                    go.Histogram(
                        x=data,
                        nbinsx=30,
                        name=loc,
                        opacity=0.55,
                        marker=dict(color=ui.SERIES_COLORS[i % len(ui.SERIES_COLORS)], line=dict(width=0)),
                        hovertemplate=f"{loc}<br>%{{x:.1f}} m/s: %{{y}} days<extra></extra>",
                    )
                )
            fig_hist.update_layout(barmode="overlay")
        fig_hist.update_layout(xaxis_title=f"Wind speed at {selected_height} (m/s)", yaxis_title="Daily records")
        ui.style_figure(fig_hist, height=370, legend=len(selected_locations) > 1, hovermode="closest")
        if len(selected_locations) > 3:
            fig_hist.update_layout(margin=dict(t=72))
        ui.plotly_chart(fig_hist, key="analytics_hist")
        ui.caption("Histogram of daily values for the filtered records. Overlaid bands in single-location mode mark mean and median.")

    with box_col:
        fig_box = go.Figure()
        if len(selected_locations) == 1:
            seasons_present = [s for s in ui.SEASON_ORDER if s in filtered["season"].dropna().unique()]
            for i, season in enumerate(seasons_present):
                data = filtered.loc[filtered["season"] == season, speed_col].dropna()
                if data.empty:
                    continue
                fig_box.add_trace(
                    go.Box(
                        y=data,
                        name=season,
                        marker=dict(color=ui.SERIES_COLORS[i % len(ui.SERIES_COLORS)]),
                        line=dict(width=1.6),
                        boxmean=True,
                        hovertemplate=f"{season}<br>%{{y:.2f}} m/s<extra></extra>",
                    )
                )
            fig_box.update_xaxes(title_text="Season")
        else:
            for i, loc in enumerate(selected_locations):
                data = filtered.loc[filtered["location"] == loc, speed_col].dropna()
                if data.empty:
                    continue
                fig_box.add_trace(
                    go.Box(
                        y=data,
                        name=loc,
                        marker=dict(color=ui.SERIES_COLORS[i % len(ui.SERIES_COLORS)]),
                        line=dict(width=1.6),
                        boxmean=True,
                        hovertemplate=f"{loc}<br>%{{y:.2f}} m/s<extra></extra>",
                    )
                )
            fig_box.update_xaxes(title_text="Location")
        fig_box.update_layout(yaxis_title=f"Wind speed at {selected_height} (m/s)")
        ui.style_figure(fig_box, height=370, legend=False, hovermode="closest")
        ui.plotly_chart(fig_box, key="analytics_box")
        ui.caption("Box plots show median, interquartile range and whiskers; the dashed marker inside each box is the mean." if len(selected_locations) == 1 else "Distribution comparison across selected locations (same y-axis).")

    ui.section_title("Seasonal averages")
    season_col_left, season_col_right = st.columns(2, gap="large")
    season_order = [s for s in ui.SEASON_ORDER if s in filtered["season"].dropna().unique()]
    season_speed = (
        filtered.groupby(["location", "season"], observed=True)[speed_col].mean().reset_index()
    )
    season_wpd = (
        filtered.groupby(["location", "season"], observed=True)["_wpd"].mean().reset_index()
    )

    with season_col_left:
        fig_season = go.Figure()
        for i, loc in enumerate(selected_locations):
            sub = season_speed[season_speed["location"] == loc].set_index("season").reindex(season_order)
            fig_season.add_trace(
                go.Bar(
                    x=season_order,
                    y=sub[speed_col],
                    name=loc,
                    marker_color=ui.SERIES_COLORS[i % len(ui.SERIES_COLORS)],
                    hovertemplate=f"{loc}<br>%{{x}}: %{{y:.2f}} m/s<extra></extra>",
                )
            )
        fig_season.update_layout(barmode="group", xaxis_title="Season", yaxis_title=f"Mean {speed_stat.lower()} speed at {selected_height} (m/s)")
        ui.style_figure(fig_season, height=370, legend=len(selected_locations) > 1, hovermode="closest")
        if len(selected_locations) > 3:
            fig_season.update_layout(margin=dict(t=72))
        ui.plotly_chart(fig_season, key="analytics_seasonal_speed")
        ui.caption("Mean wind speed by meteorological season (Winter = Dec–Feb; Spring = Mar–May; Summer = Jun–Aug; Autumn = Sep–Nov).")

    with season_col_right:
        fig_season_wpd = go.Figure()
        for i, loc in enumerate(selected_locations):
            sub = season_wpd[season_wpd["location"] == loc].set_index("season").reindex(season_order)
            fig_season_wpd.add_trace(
                go.Bar(
                    x=season_order,
                    y=sub["_wpd"],
                    name=loc,
                    marker_color=ui.SERIES_COLORS[i % len(ui.SERIES_COLORS)],
                    hovertemplate=f"{loc}<br>%{{x}}: %{{y:.1f}} W/m²<extra></extra>",
                )
            )
        fig_season_wpd.update_layout(barmode="group", xaxis_title="Season", yaxis_title=f"Mean power density at {selected_height} (W/m²)")
        ui.style_figure(fig_season_wpd, height=370, legend=len(selected_locations) > 1, hovermode="closest")
        if len(selected_locations) > 3:
            fig_season_wpd.update_layout(margin=dict(t=72))
        ui.plotly_chart(fig_season_wpd, key="analytics_seasonal_wpd")
        ui.caption("Power density = ½ρv³ using daily average wind speed at the selected height; it amplifies differences at higher wind speeds.")

# ----------------------------------------------- Wind rose & operations
with tab_rose:
    ui.section_title("Wind direction and turbine operating range")
    direction_col = f"wind_direction_{selected_height}"
    rose_col, ops_col = st.columns([1.05, 1.0], gap="large")

    with rose_col:
        if direction_col not in df.columns:
            st.info(f"Wind direction is only available for 10 m and 50 m in this dataset; `{selected_height}` has no direction column.")
        else:
            if len(selected_locations) > 1:
                rose_location = st.selectbox(
                    "Location for wind rose", selected_locations, key="analytics_rose_loc"
                )
            else:
                rose_location = selected_locations[0]
            rose_df = filtered[filtered["location"] == rose_location][[direction_col, base_speed_col]].dropna()
            rose_speed = pd.to_numeric(rose_df[base_speed_col], errors="coerce")
            rose_dir = pd.to_numeric(rose_df[direction_col], errors="coerce")
            valid = rose_speed.notna() & rose_dir.notna() & (rose_speed >= 0)
            rose_speed = rose_speed[valid]
            rose_dir = rose_dir[valid]
            if rose_speed.empty:
                st.info("No valid wind direction/speed pairs are available for this selection.")
            else:
                compass = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
                sector_idx = (((rose_dir % 360) + 11.25) % 360 / 22.5).astype(int) % 16
                sectors = pd.Series(sector_idx.to_numpy(), name="sector")
                grouped = pd.DataFrame({"sector": sectors, "speed": rose_speed.to_numpy()}).groupby("sector")["speed"].agg(["size", "mean"]).reindex(range(16)).fillna(0)
                total = grouped["size"].sum()
                percentages = grouped["size"] / max(1.0, total) * 100
                means = grouped["mean"].to_numpy()
                calm_pct = float((rose_speed < 0.5).mean() * 100)

                fig_rose = go.Figure(
                    go.Barpolar(
                        r=percentages.to_numpy(),
                        theta=compass,
                        marker=dict(
                            color=means,
                            colorscale=[[0.0, "#115e59"], [0.55, "#2dd4bf"], [1.0, "#facc15"]],
                            colorbar=dict(title=dict(text="Mean speed<br>(m/s)", font=dict(size=11)), thickness=12),
                            line=dict(color="#0b1120", width=0.8),
                        ),
                        customdata=np.stack([grouped["size"].to_numpy(), means], axis=-1),
                        hovertemplate="%{theta}<br>%{customdata[0]:.0f} records (%{r:.1f}%)<br>Mean speed: %{customdata[1]:.2f} m/s<extra></extra>",
                    )
                )
                fig_rose.update_layout(
                    polar=dict(
                        angularaxis=dict(
                            direction="clockwise", rotation=90, gridcolor=ui.PALETTE["grid"],
                            linecolor=ui.PALETTE["axis"], tickfont=dict(size=10),
                        ),
                        radialaxis=dict(
                            ticksuffix="%", angle=45, gridcolor=ui.PALETTE["grid"],
                            linecolor=ui.PALETTE["axis"], tickfont=dict(size=9),
                        ),
                        bgcolor="rgba(0,0,0,0)",
                    ),
                    showlegend=False,
                )
                ui.style_figure(fig_rose, height=430, legend=False, hovermode="closest")
                fig_rose.update_layout(
                    showlegend=False,
                    margin=dict(l=54, r=66, t=24, b=24),
                    polar=dict(
                        angularaxis=dict(
                            direction="clockwise", rotation=90, gridcolor=ui.PALETTE["grid"],
                            linecolor=ui.PALETTE["axis"], tickfont=dict(size=10),
                        ),
                        radialaxis=dict(
                            ticksuffix="%", angle=45, gridcolor=ui.PALETTE["grid"],
                            linecolor=ui.PALETTE["axis"], tickfont=dict(size=9),
                        ),
                        bgcolor="rgba(0,0,0,0)",
                    ),
                )
                ui.plotly_chart(fig_rose, key="analytics_wind_rose")
                ui.caption(
                    f"{rose_location} · {len(rose_speed):,} records at {selected_height}. Bars show the percentage of records "
                    f"blowing from each 22.5° sector; colour shows mean speed in that sector. Calm share (< 0.5 m/s): {calm_pct:.1f}%."
                )

    with ops_col:
        if op_col not in df.columns:
            st.info(f"Turbine operating status is not available for {selected_height} in this dataset.")
        else:
            op_counts = pd.crosstab(filtered["location"], filtered[op_col], normalize="index") * 100
            status_order = [s for s in TURBINE_STATUS_ORDER if s in op_counts.columns]
            op_counts = op_counts.reindex(index=selected_locations, columns=status_order).fillna(0)
            colors = {"Operating": ui.PALETTE["teal"], "Below cut-in": ui.PALETTE["amber"], "Above cut-out": ui.PALETTE["rose"]}
            fig_ops = go.Figure()
            for status in status_order:
                values = op_counts[status].to_numpy()
                fig_ops.add_trace(
                    go.Bar(
                        x=op_counts.index.tolist(),
                        y=values,
                        name=status,
                        marker_color=colors.get(status, ui.PALETTE["slate"]),
                        text=[f"{v:.0f}%" if v >= 8 else "" for v in values],
                        textposition="inside",
                        insidetextanchor="middle",
                        textfont=dict(color="#0b1120", size=11),
                        hovertemplate=f"%{{x}}<br>{status}: %{{y:.1f}}%<extra></extra>",
                    )
                )
            fig_ops.update_layout(
                barmode="group" if len(op_counts.index) == 1 else "stack",
                xaxis_title="Location",
                yaxis_title="Share of filtered days (%)",
                yaxis=dict(range=[0, 100]),
            )
            ui.style_figure(fig_ops, height=430, legend=True, hovermode="closest")
            ui.plotly_chart(fig_ops, key="analytics_turbine_status")
            ui.caption(
                "Derived from the dataset's operating-status column: Operating = 3–25 m/s; Below cut-in < 3 m/s; Above cut-out > 25 m/s. "
                f"Source column: {op_col}."
            )

# ------------------------------------------------------ Statistics & data
with tab_data:
    ui.section_title("Summary statistics")
    rows = []
    for loc in selected_locations:
        sub = filtered[filtered["location"] == loc]
        vals = pd.to_numeric(sub[speed_col], errors="coerce").dropna()
        if vals.empty:
            continue
        rows.append(
            {
                "Location": loc,
                "Records": int(len(sub)),
                "Period": f"{sub['date'].min():%Y-%m-%d} → {sub['date'].max():%Y-%m-%d}",
                "Mean (m/s)": round(float(vals.mean()), 2),
                "Median (m/s)": round(float(vals.median()), 2),
                "Std dev (m/s)": round(float(vals.std()), 2) if len(vals) > 1 else 0.0,
                "Min (m/s)": round(float(vals.min()), 2),
                "Max (m/s)": round(float(vals.max()), 2),
                "P95 (m/s)": round(float(vals.quantile(0.95)), 2),
                "Mean WPD (W/m²)": round(float(sub["_wpd"].mean()), 1),
                "Operating days (%)": round(float((sub[op_col] == "Operating").mean() * 100), 1) if op_col in sub.columns else None,
            }
        )
    if rows:
        summary_df = pd.DataFrame(rows)
        stats_config = {
            "Location": st.column_config.TextColumn("Location", width="medium"),
            "Records": st.column_config.NumberColumn("Records", width="small", format="%d"),
            "Period": st.column_config.TextColumn("Period", width="medium"),
            **{c: st.column_config.NumberColumn(c, width="small") for c in summary_df.columns if c not in ("Location", "Records", "Period")},
        }
        st.dataframe(
            summary_df,
            width="stretch",
            hide_index=True,
            column_config=stats_config,
            key="analytics_stats_table",
        )
        ui.caption(
            f"Statistics are computed on the filtered records for {speed_col} and the power-density series; "
            f"{len(filtered):,} total rows across {len(selected_locations)} "
            f"{'location' if len(selected_locations) == 1 else 'locations'}."
        )
    else:
        st.info("No summary statistics are available for the current selection.")

    ui.section_title("Filtered data preview and export")
    class_col = f"wind_resource_class_{selected_height}"
    if class_col not in filtered.columns:
        class_col = "wind_resource_class_50m" if "wind_resource_class_50m" in filtered.columns else "wind_resource_class_10m"
    compact_cols = [
        "date", "location", "season", "year", base_speed_col,
        speed_col,
        f"wind_direction_{selected_height}",
        wpd_col,
        class_col,
        op_col,
        "temperature_2m", "air_density",
    ]
    compact_cols = list(dict.fromkeys(c for c in compact_cols if c in filtered.columns))
    show_all_cols = st.checkbox("Show all dataset columns", value=False, key="analytics_show_all_cols")
    preview_cols = [
        "date", "location", "season", "year",
        "wind_speed_2m", "wind_speed_10m", "wind_speed_50m",
        "wind_direction_10m", "wind_direction_50m",
        "wind_power_density_10m", "wind_power_density_50m",
        "wind_resource_class_10m", "wind_resource_class_50m",
        "turbine_operational_10m", "turbine_operational_50m",
        "temperature_2m", "surface_pressure", "relative_humidity_2m", "precipitation", "air_density",
        "latitude", "longitude",
    ]
    preview_cols = [c for c in preview_cols if c in filtered.columns] if show_all_cols else compact_cols
    preview_rows = st.selectbox("Rows to preview", [50, 100, 250, 500], index=1, key="analytics_preview_rows")
    preview_df = filtered.sort_values(["date", "location"])[preview_cols].head(int(preview_rows)).copy()
    preview_df["date"] = pd.to_datetime(preview_df["date"]).dt.strftime("%Y-%m-%d")
    if not show_all_cols:
        label_map = {
            "date": "Date",
            "location": "Location",
            "season": "Season",
            "year": "Year",
            base_speed_col: f"Speed {selected_height}",
            speed_col: f"{speed_stat} {selected_height}",
            f"wind_direction_{selected_height}": f"Dir {selected_height}",
            wpd_col: f"WPD {selected_height}",
            class_col: "Class",
            op_col: "Op status",
            "temperature_2m": "Temp °C",
            "air_density": "Air ρ",
        }
        preview_df = preview_df.rename(columns=label_map)
    numeric_formats = {
        f"Speed {selected_height}": "%.2f",
        f"{speed_stat} {selected_height}": "%.2f",
        f"Dir {selected_height}": "%.1f",
        f"WPD {selected_height}": "%.1f",
        "Temp °C": "%.1f",
        "Air ρ": "%.3f",
    }
    preview_config = {}
    for c in preview_df.columns:
        if pd.api.types.is_numeric_dtype(preview_df[c]):
            fmt = numeric_formats.get(c)
            preview_config[c] = (
                st.column_config.NumberColumn(c, width="small", format=fmt)
                if fmt
                else st.column_config.NumberColumn(c, width="small")
            )
        else:
            preview_config[c] = st.column_config.TextColumn(
                c,
                width="small" if c in ("Season", "Year", "Class", "Op status", "Date") else "medium",
            )
    st.dataframe(
        preview_df,
        width="stretch",
        hide_index=True,
        height=380,
        column_config=preview_config,
        key="analytics_data_table",
    )
    ui.caption(
        f"Showing the first {len(preview_df):,} of {len(filtered):,} filtered rows (scroll inside the table). "
        "Units: wind speed m/s, direction degrees, WPD W/m², temperature °C, air density kg/m³. "
        "The download below always exports all filtered rows and all columns."
    )

    export_df = filtered.drop(columns=["_wpd"], errors="ignore")
    with st.container(border=True):
        export_cols = st.columns([1.1, 1.0, 1.0], vertical_alignment="bottom")
        with export_cols[0]:
            export_format = st.radio(
                "Export format", ["CSV", "Excel", "JSON"], horizontal=True, key="analytics_export_format"
            )
        with export_cols[1]:
            export_name = st.text_input("File name (without extension)", value="wind_data_filtered", key="analytics_export_name")
        safe_name = "".join(ch for ch in export_name.strip() if ch.isalnum() or ch in ("_", "-", " ")).strip() or "wind_data_filtered"
        try:
            payload, mime, ext = export_dataframe(export_df, export_format)
        except Exception as exc:
            st.error(f"Could not prepare the {export_format} export: {exc}")
        else:
            with export_cols[2]:
                st.download_button(
                    label=f"Download {len(export_df):,} rows ({export_format})",
                    data=payload,
                    file_name=f"{safe_name}.{ext}",
                    mime=mime,
                    key="analytics_download",
                    type="primary",
                    width="stretch",
                )
        ui.caption("Exports include every filtered row and all columns. Excel/JSON preparation happens for the selected format only.")

ui.render_footer("NASA POWER daily data · Wind Analytics")
