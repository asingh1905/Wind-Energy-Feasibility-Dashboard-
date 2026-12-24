from __future__ import annotations

import calendar
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils import ui
from utils.data_loader import (
    export_dataframe,
    get_available_heights,
    get_available_years,
    get_location_list,
)
from utils.energy import (
    TERRAIN_ALPHA,
    TURBINE_SPECS,
    estimate_city_production,
    turbine_power_curve_data,
    turbine_spec_table,
)

ui.configure_page("Energy Production", "⚡")
df = ui.load_data_or_stop()
cities = get_location_list(df)
heights = get_available_heights(df)
years = get_available_years(df)

if df.empty or not cities or not heights:
    st.error("The dataset does not contain usable observations for energy estimates.")
    st.stop()

with st.sidebar:
    st.markdown("### Plant configuration")
    mode = st.radio("Study mode", ["Single location", "Compare locations"], key="energy_mode")
    if mode == "Single location":
        selected_locations = [
            st.selectbox(
                "Location",
                cities,
                index=cities.index("Silchar") if "Silchar" in cities else 0,
                key="energy_single_loc",
            )
        ]
    else:
        selected_locations = st.multiselect(
            "Locations (up to 5)",
            cities,
            default=cities[:2],
            max_selections=5,
            key="energy_multi_loc",
        )

    turbine_name = st.selectbox(
        "Turbine model",
        list(TURBINE_SPECS.keys()),
        index=list(TURBINE_SPECS.keys()).index("2.0 MW"),
        key="energy_turbine",
    )
    n_turbines = st.slider("Turbines in farm", 1, 100, 20, key="energy_n_turbines")
    selected_height = st.selectbox(
        "Measured wind-speed height",
        heights,
        index=heights.index("50m") if "50m" in heights else 0,
        key="energy_height",
        help="Daily measured wind speed is extrapolated from this height to the turbine hub height.",
    )
    terrain = st.selectbox(
        "Terrain / shear setting",
        list(TERRAIN_ALPHA.keys()),
        index=list(TERRAIN_ALPHA.keys()).index("Open flat terrain"),
        key="energy_terrain",
        help="Empirical Hellmann wind-profile exponent used for height extrapolation.",
    )
    period_choice = st.selectbox(
        "Analysis period",
        ["All years (annual average)"] + [str(y) for y in sorted(years, reverse=True)],
        key="energy_period",
    )

    with st.expander("Loss assumptions (optional)", expanded=False):
        availability_pct = st.slider("Availability (%)", 80.0, 100.0, 100.0, 0.5, key="energy_availability")
        wake_loss_pct = st.slider("Wake losses (%)", 0.0, 25.0, 0.0, 0.5, key="energy_wake")
        other_loss_pct = st.slider("Electrical / other losses (%)", 0.0, 20.0, 0.0, 0.5, key="energy_other")
        st.caption("Defaults are gross (no losses). Adjust these only when you want a loss-adjusted screening estimate.")

    use_density = st.toggle(
        "Apply air-density correction",
        value=True,
        key="energy_density",
        help="Scales wind speed by (ρ / 1.225)^(1/3) before evaluating the power curve.",
    )
    st.divider()
    st.caption(
        "Estimates are screening-level calculations using daily NASA POWER wind speeds, a simplified turbine curve, "
        "and no site calibration. They are not bankable yield assessments."
    )

if not selected_locations:
    st.info("Select at least one location in the sidebar to calculate energy output.")
    st.stop()

base_speed_col = f"wind_speed_{selected_height}"
if base_speed_col not in df.columns:
    st.error(f"Column `{base_speed_col}` is not available.")
    st.stop()

filtered_base = df[df["location"].isin(selected_locations)]
period_label = period_choice
if period_choice != "All years (annual average)":
    filtered_base = filtered_base[filtered_base["year"] == int(period_choice)]

if filtered_base.empty:
    st.warning("No records match the selected period and locations.")
    st.stop()

results = []
for loc in selected_locations:
    city_df = filtered_base[filtered_base["location"] == loc]
    res = estimate_city_production(
        city_df,
        wind_column=base_speed_col,
        turbine_name=turbine_name,
        n_turbines=n_turbines,
        measurement_height=selected_height,
        terrain=terrain,
        use_density=use_density,
        availability_pct=availability_pct,
        wake_loss_pct=wake_loss_pct,
        other_loss_pct=other_loss_pct,
    )
    if res is not None:
        res["location"] = loc
        results.append(res)

if not results:
    st.warning("No valid observations were available for the selected configuration.")
    st.stop()

results_by_loc = {r["location"]: r for r in results}
primary = results[0]
start_date = min(r["start_date"] for r in results)
end_date = max(r["end_date"] for r in results)
loss_factor = primary["loss_factor"]
alpha = primary["alpha"]
spec = TURBINE_SPECS[turbine_name]
turbine_word = "turbine" if n_turbines == 1 else "turbines"
location_word = "location" if len(results) == 1 else "locations"

ui.hero(
    "Wind farm energy estimates",
    (
        f"{n_turbines} × {turbine_name} {turbine_word} extrapolated from {selected_height} measurements "
        f"to {spec['hub_height_m']:.0f} m hub height · {period_label}. "
        f"{len(results)} {location_word} evaluated across {start_date:%d %b %Y} – {end_date:%d %b %Y}."
    ),
    "Screening estimate · explicit assumptions",
)

total_capacity_mw = sum(r["installed_capacity_mw"] for r in results)
total_energy_mwh = sum(r["annual_energy_mwh"] for r in results)
mean_cf = float(np.mean([r["capacity_factor_pct"] for r in results]))
mean_hub_speed = float(np.mean([r["avg_hub_speed_ms"] for r in results]))
best_result = max(results, key=lambda r: r["capacity_factor_pct"])

if len(results) == 1:
    ui.metric_cards(
        [
            {"label": "Installed capacity", "value": f"{primary['installed_capacity_mw']:.1f} MW", "help": f"{n_turbines} × {turbine_name} turbines."},
            {"label": "Average farm output", "value": f"{primary['avg_power_mw']:.2f} MW", "help": f"Mean daily farm power after the selected loss factor; mean hub-height wind {primary['avg_hub_speed_ms']:.2f} m/s."},
            {"label": "Capacity factor", "value": f"{primary['capacity_factor_pct']:.1f}%", "help": "Average power divided by installed capacity."},
            {"label": "Annualised energy", "value": f"{primary['annual_energy_mwh']:,.0f} MWh", "help": "Mean power × 8760 hours/year; not directly summed from a single calendar year unless the period is a full year."},
        ]
    )
else:
    ui.metric_cards(
        [
            {"label": "Locations", "value": str(len(results)), "help": "Locations compared with the same turbine and loss assumptions."},
            {"label": "Total capacity", "value": f"{total_capacity_mw:.1f} MW", "help": "Sum of installed capacity across selected locations."},
            {"label": "Best location", "value": str(best_result["location"]), "help": f"Highest capacity factor: {best_result['capacity_factor_pct']:.1f}% (mean across locations: {mean_cf:.1f}%)."},
            {"label": "Total annual energy", "value": f"{total_energy_mwh:,.0f} MWh", "help": "Sum of location annualised energy at 8760 h/year."},
        ]
    )
ui.caption(
    f"Mean hub-height wind: {mean_hub_speed:.2f} m/s · loss factor: {loss_factor * 100:.1f}% · "
    f"air-density correction {'on' if use_density else 'off'} · alpha = {alpha:.2f} ({terrain}) · "
    f"{primary['valid_days']:,} days analysed for {primary['location']} "
    f"({primary['start_date']:%d %b %Y} – {primary['end_date']:%d %b %Y})."
)
short_periods = [r for r in results if r["valid_days"] < 365]
if short_periods and period_choice != "All years (annual average)":
    names = ", ".join(r["location"] for r in short_periods[:4])
    ui.note(
        f"The selected period has fewer than 365 days of data for {names} "
        f"(as few as {min(r['valid_days'] for r in short_periods):,} days). "
        "Annualised energy assumes the average output over the available days continues for 8760 hours/year; interpret it with caution.",
        warning=True,
    )

tab_perf, tab_month, tab_curve, tab_method = st.tabs(
    ["Plant performance", "Monthly profile", "Power curve & inputs", "Methodology & export"]
)

with tab_perf:
    ui.section_title("Location summary")
    summary_rows = []
    for res in results:
        summary_rows.append(
            {
                "Location": res["location"],
                "Turbines": res["n_turbines"],
                "Capacity (MW)": round(res["installed_capacity_mw"], 2),
                "Height meas→hub (m)": f"{res['measurement_height_m']:.0f} → {res['hub_height_m']:.0f}",
                "Mean hub wind (m/s)": round(res["avg_hub_speed_ms"], 2),
                "Average power (MW)": round(res["avg_power_mw"], 2),
                "Capacity factor (%)": round(res["capacity_factor_pct"], 2),
                "Annualised energy (MWh)": round(res["annual_energy_mwh"], 1),
                "Full-load hours (h/yr)": round(res["equivalent_full_load_hours"], 1),
                "Days analysed": res["valid_days"],
                "Period": f"{res['start_date']:%Y-%m-%d} → {res['end_date']:%Y-%m-%d}",
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_config = {
        "Location": st.column_config.TextColumn("Location", width="medium"),
        "Height meas→hub (m)": st.column_config.TextColumn("Height meas→hub (m)", width="small"),
        "Period": st.column_config.TextColumn("Period", width="medium"),
        **{
            c: st.column_config.NumberColumn(c, width="small")
            for c in summary_df.columns
            if c not in ("Location", "Height meas→hub (m)", "Period")
        },
    }
    st.dataframe(
        summary_df,
        width="stretch",
        hide_index=True,
        column_config=summary_config,
        key="energy_summary_table",
    )
    ui.caption(
        "Capacity factor = mean farm power / installed capacity × 100%. Annualised energy = mean farm power × 8760 h. "
        "Full-load hours = annualised energy / installed capacity. All values reflect the sidebar configuration."
    )

    if len(results) > 1:
        ranking = summary_df.sort_values("Capacity factor (%)")
        fig_cf = go.Figure(
            go.Bar(
                x=ranking["Capacity factor (%)"],
                y=ranking["Location"],
                orientation="h",
                marker=dict(color=ui.sequential_colors(ranking["Capacity factor (%)"]), line=dict(width=0)),
                text=[f"{v:.1f}%" for v in ranking["Capacity factor (%)"]],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{y}<br>Capacity factor: %{x:.2f}%<extra></extra>",
            )
        )
        fig_cf.update_layout(xaxis_title="Capacity factor (%)", xaxis=dict(range=[0, float(ranking["Capacity factor (%)"].max()) * 1.22]))
        ui.style_figure(fig_cf, height=max(330, len(results) * 50 + 120), legend=False, hovermode="closest")
        fig_cf.update_yaxes(automargin=True)
        fig_cf.update_layout(margin=dict(l=10, r=24, t=20, b=30))
        ui.section_title("Capacity-factor comparison")
        ui.plotly_chart(fig_cf, key="energy_cf_ranking")
        ui.caption("Higher capacity factor means a greater share of installed capacity is produced on average. Values are gross or loss-adjusted according to the sidebar settings.")
    else:
        daily_power = primary["daily"]["power_mw"].dropna()
        fig_hist = go.Figure(
            go.Histogram(
                x=daily_power,
                nbinsx=40,
                marker=dict(color="rgba(45, 212, 191, 0.72)", line=dict(color="#0b1120", width=0.5)),
                hovertemplate="%{x:.2f} MW: %{y} days<extra></extra>",
            )
        )
        if not daily_power.empty:
            mean_power = float(daily_power.mean())
            fig_hist.add_vline(x=mean_power, line=dict(color=ui.PALETTE["amber"], width=2, dash="dash"))
            fig_hist.add_annotation(
                xref="paper", yref="paper", x=0.98, y=0.98, xanchor="right", yanchor="top", showarrow=False,
                text=f"Mean {mean_power:.2f} MW",
                font=dict(size=11, color="#e2e8f0"),
                bgcolor="rgba(15,23,42,0.72)", bordercolor=ui.PALETTE["border"], borderpad=4,
            )
        fig_hist.update_layout(xaxis_title="Farm power output (MW)", yaxis_title="Days")
        ui.style_figure(fig_hist, height=350, legend=False, hovermode="closest")
        ui.section_title("Distribution of daily farm power")
        ui.plotly_chart(fig_hist, key="energy_power_hist")
        ui.caption("Daily mean farm power over all analysed days before summing to annual energy. Each day is weighted equally.")

with tab_month:
    if len(results) > 1:
        chosen_loc = st.selectbox("Location for monthly profile", [r["location"] for r in results], key="energy_month_loc")
    else:
        chosen_loc = results[0]["location"]
    chosen = results_by_loc[chosen_loc]
    monthly = chosen["monthly"].copy()
    monthly["month_label"] = [calendar.month_abbr[int(m)] for m in monthly["month"]]

    fig_month = make_subplots(specs=[[{"secondary_y": True}]])
    fig_month.add_trace(
        go.Bar(
            x=monthly["month_label"],
            y=monthly["avg_power_mw"],
            name="Farm power (MW)",
            marker=dict(color="rgba(45, 212, 191, 0.72)", line=dict(width=0)),
            hovertemplate="%{x}: %{y:.2f} MW<extra></extra>",
        ),
        secondary_y=False,
    )
    fig_month.add_trace(
        go.Scatter(
            x=monthly["month_label"],
            y=monthly["avg_speed_hub_ms"],
            name="Hub wind (m/s)",
            mode="lines+markers",
            line=dict(color=ui.PALETTE["amber"], width=2.6),
            marker=dict(size=6),
            hovertemplate="%{x}: %{y:.2f} m/s<extra></extra>",
        ),
        secondary_y=True,
    )
    fig_month.update_yaxes(title_text="Average farm power (MW)", secondary_y=False)
    fig_month.update_yaxes(title_text="Mean hub-height wind speed (m/s)", secondary_y=True, showgrid=False)
    fig_month.update_xaxes(title_text="Month")
    ui.style_figure(fig_month, height=400, legend=True, hovermode="x unified")
    fig_month.update_yaxes(title_text="Average farm power (MW)", secondary_y=False, tickformat=".2f", nticks=6, title_standoff=8)
    fig_month.update_yaxes(title_text="Mean hub-height wind speed (m/s)", secondary_y=True, showgrid=False, tickformat=".2f", nticks=6, title_standoff=8)
    ui.section_title(f"Monthly energy profile · {chosen_loc}")
    ui.plotly_chart(fig_month, key="energy_monthly_profile")
    ui.caption(
        f"{chosen_loc} · {chosen['turbine_name']} × {chosen['n_turbines']} · {chosen['valid_days']:,} days analysed. "
        "Monthly means are computed from daily output; missing months in a partial year are shown as zero."
    )
    monthly_view = (
        monthly[["month_label", "days", "avg_speed_hub_ms", "avg_power_mw", "energy_mwh"]]
        .rename(columns={
            "month_label": "Month",
            "days": "Days",
            "avg_speed_hub_ms": "Mean hub wind (m/s)",
            "avg_power_mw": "Average power (MW)",
            "energy_mwh": "Energy in month (MWh)",
        })
        .round(2)
    )
    monthly_view["Days"] = monthly_view["Days"].astype(int)
    st.dataframe(monthly_view, width="stretch", hide_index=True, key="energy_monthly_table")

with tab_curve:
    curve_col1, curve_col2 = st.columns([1.0, 1.0], gap="large")
    with curve_col1:
        curve_df = turbine_power_curve_data(
            spec_name=turbine_name,
            max_speed=26.0,
            air_density=1.225,
            use_density=False,
        )
        fig_curve = go.Figure(
            go.Scatter(
                x=curve_df["wind_speed_ms"],
                y=curve_df["power_kw"],
                mode="lines",
                line=dict(color=ui.PALETTE["teal"], width=2.8),
                name="Single-turbine power curve",
                fill="tozeroy",
                fillcolor="rgba(45, 212, 191, 0.10)",
                hovertemplate="%{x:.1f} m/s: %{y:.0f} kW<extra></extra>",
            )
        )
        for value, label, color in [
            (spec["cut_in_ms"], "Cut-in", ui.PALETTE["amber"]),
            (spec["rated_speed_ms"], "Rated", ui.PALETTE["sky"]),
            (spec["cut_out_ms"], "Cut-out", ui.PALETTE["rose"]),
        ]:
            fig_curve.add_shape(type="line", x0=value, x1=value, y0=0, y1=spec["rated_power_kw"] * 1.05, line=dict(color=color, width=1.3, dash="dash"))
            fig_curve.add_annotation(x=value, y=spec["rated_power_kw"] * 1.08, text=f"{label} {value:g} m/s", showarrow=False, font=dict(size=11, color=color))
        fig_curve.update_layout(xaxis_title="Wind speed at hub height (m/s)", yaxis_title="Power per turbine (kW)", yaxis=dict(range=[0, spec["rated_power_kw"] * 1.18]))
        ui.style_figure(fig_curve, height=380, legend=False, hovermode="x unified")
        ui.section_title("Single-turbine power curve")
        ui.plotly_chart(fig_curve, key="energy_power_curve")
        ui.caption(
            f"{turbine_name} illustrative curve at standard air density (1.225 kg/m³): 0 below {spec['cut_in_ms']:g} m/s and at/above "
            f"{spec['cut_out_ms']:g} m/s; cubic ramp between cut-in and {spec['rated_speed_ms']:g} m/s; rated power capped at {spec['rated_power_kw']/1000:.1f} MW."
        )

    with curve_col2:
        if len(results) > 1:
            scatter_loc = st.selectbox("Location for speed–power scatter", [r["location"] for r in results], key="energy_scatter_loc")
        else:
            scatter_loc = results[0]["location"]
        scatter_res = results_by_loc[scatter_loc]
        daily = scatter_res["daily"]
        if len(daily) > 1600:
            daily = daily.sample(1600, random_state=42)
        fig_scatter = go.Figure(
            go.Scatter(
                x=daily["wind_speed_hub_ms"],
                y=daily["power_mw"],
                mode="markers",
                marker=dict(color="rgba(45, 212, 191, 0.55)", size=5, line=dict(width=0)),
                hovertemplate="Hub wind: %{x:.2f} m/s<br>Farm power: %{y:.2f} MW<extra></extra>",
                name="Daily values",
            )
        )
        fig_scatter.update_layout(xaxis_title="Hub-height wind speed (m/s)", yaxis_title="Farm power output (MW)")
        ui.style_figure(fig_scatter, height=380, legend=False, hovermode="closest")
        ui.section_title(f"Speed vs power · {scatter_loc}")
        ui.plotly_chart(fig_scatter, key="energy_power_scatter")
        ui.caption(
            f"Up to 1,600 daily points sampled deterministically from {scatter_loc}; each point uses the configured height extrapolation, "
            f"air-density correction ({'on' if use_density else 'off'}) and loss factor ({loss_factor*100:.1f}%)."
        )

    ui.section_title("Turbine model inputs")
    spec_df = turbine_spec_table()
    st.dataframe(spec_df, width="stretch", hide_index=True, key="energy_turbine_specs")
    ui.caption("Specific power = rated power / swept area. Turbine geometries are illustrative screening assumptions, not manufacturer guarantees.")

with tab_method:
    ui.section_title("Methodology and assumptions")
    st.markdown(
        f"""
        **Measurement height → hub height.** Observed daily wind speed at {selected_height} is extrapolated to
        {spec['hub_height_m']:.0f} m with the empirical power-law wind profile
        `v_hub = v_meas × (z_hub / z_meas)^α`, using **α = {alpha:.2f}** ({terrain}). The Hellmann exponent is
        an empirical approximation; real sites vary with stability, roughness and terrain.

        **Air-density correction.** When enabled, the wind speed used on the power curve is adjusted to standard
        density: `v_eff = v_hub × (ρ / 1.225)^(1/3)`, where `ρ` is the dataset's daily `air_density` (kg/m³).
        This follows the common density-normalisation approach used for power-curve comparison; this dashboard
        remains a screening approximation rather than an IEC power-performance test.

        **Simplified power curve.** For a {spec['rated_power_kw']/1000:.1f} MW turbine
        (selected model: {turbine_name}, hub height {spec['hub_height_m']:.0f} m):
        - `P = 0` when `v_eff < {spec['cut_in_ms']:g} m/s` (below cut-in) or `v_eff ≥ {spec['cut_out_ms']:g} m/s` (cut-out);
        - between cut-in and {spec['rated_speed_ms']:g} m/s: `P = P_rated × (v_eff³ − v_in³) / (v_rated³ − v_in³)`;
        - between {spec['rated_speed_ms']:g} and {spec['cut_out_ms']:g} m/s: `P = P_rated`.
        This cubic ramp is a transparent simplified curve, **not** a manufacturer power curve.

        **Farm output and energy.** Farm power = single-turbine power × turbine count × combined loss factor,
        where the combined loss factor is availability × (1 − wake loss) × (1 − other losses). Daily mean power × 24 h gives daily energy;
        annualised energy = mean daily power × 8760 h. Capacity factor = mean power / installed capacity;
        full-load hours = annualised energy / installed capacity.

        **Current settings.** {n_turbines} × {turbine_name}; {selected_height} → {spec['hub_height_m']:.0f} m;
        alpha = {alpha:.2f}; density correction {'on' if use_density else 'off'}; availability
        {availability_pct:.1f}%, wake {wake_loss_pct:.1f}%, other losses {other_loss_pct:.1f}%
        (combined loss factor {loss_factor*100:.1f}%); period: {period_label}.

        **Scope and limitations.** NASA POWER values are daily means at reanalysis/point locations, not
        measurements at a proposed turbine site. This is a transparent screening estimate. It excludes
        terrain speed-up, complex-flow effects, turbulence, icing, curtailment, grid availability, detailed
        wake modelling, electrical losses beyond the optional input, and manufacturer-specific curves.
        """
    )

    ui.section_title("Export results")
    if len(results) > 1:
        chosen_export_loc = st.selectbox("Location for monthly export", [r["location"] for r in results], key="energy_export_loc")
    else:
        chosen_export_loc = results[0]["location"]
    summary_bytes, summary_mime, summary_ext = export_dataframe(summary_df, "CSV")
    monthly_export = results_by_loc[chosen_export_loc]["monthly"].copy()
    monthly_export["month_name"] = [calendar.month_name[int(m)] for m in monthly_export["month"]]
    monthly_bytes, monthly_mime, monthly_ext = export_dataframe(monthly_export, "CSV")
    dl_cols = st.columns(2)
    with dl_cols[0]:
        st.download_button(
            "Download location summary (CSV)",
            data=summary_bytes,
            file_name="wind_farm_summary.csv",
            mime=summary_mime,
            key="energy_download_summary",
            width="stretch",
        )
    with dl_cols[1]:
        st.download_button(
            "Download monthly profile (CSV)",
            data=monthly_bytes,
            file_name=f"wind_farm_monthly_{chosen_export_loc.lower().replace(' ', '_')}.csv",
            mime=monthly_mime,
            key="energy_download_monthly",
            width="stretch",
        )
    ui.caption("Summary includes selected turbine, loss assumptions, capacity factor, annualised energy and days analysed. Monthly CSV includes all 12 calendar months.")

ui.render_footer("NASA POWER daily data · Energy Production")
