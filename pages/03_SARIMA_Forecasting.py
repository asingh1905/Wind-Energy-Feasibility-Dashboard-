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
    column_label,
    column_unit,
    export_dataframe,
    get_analysis_parameters,
    get_location_list,
    prepare_monthly_series,
)
from utils.forecasting import (
    MIN_HISTORY_MONTHS,
    build_forecast_table,
    cached_sarima_forecast,
)

ui.configure_page("SARIMA Forecasting", "📈")
df = ui.load_data_or_stop()
cities = get_location_list(df)
parameters = get_analysis_parameters(df)

if df.empty or not cities or not parameters:
    st.error("The dataset does not contain usable monthly series for forecasting.")
    st.stop()

with st.sidebar:
    st.markdown("### Forecast settings")
    selected_location = st.selectbox(
        "Location",
        cities,
        index=cities.index("Silchar") if "Silchar" in cities else 0,
        key="sarima_location",
    )
    default_param = "wind_speed_50m" if "wind_speed_50m" in parameters else parameters[0]
    selected_parameter = st.selectbox(
        "Target variable",
        parameters,
        index=parameters.index(default_param),
        format_func=column_label,
        key="sarima_parameter",
    )
    horizon_months = st.slider(
        "Forecast horizon (months)", 3, 18, 6, key="sarima_horizon",
        help="Months forecast beyond the last monthly observation.",
    )
    context_months = st.slider(
        "History shown on chart (months)", 12, 120, 48, key="sarima_context",
        help="This only changes the chart window; it does not change the fitted model.",
    )
    st.divider()

selected_series = None
series_error = None
try:
    selected_series = prepare_monthly_series(df, selected_location, selected_parameter)
except Exception as exc:
    series_error = str(exc)

can_run = selected_series is not None and len(selected_series) >= MIN_HISTORY_MONTHS

with st.sidebar:
    run_clicked = st.button(
        "Run SARIMA forecast",
        type="primary",
        width="stretch",
        disabled=not can_run,
        key="sarima_run_button",
    )
    if series_error:
        st.caption(f"Cannot prepare the series: {series_error}")
    elif not can_run and selected_series is not None:
        st.caption(
            f"This location has {len(selected_series)} monthly observations; "
            f"at least {MIN_HISTORY_MONTHS} are required for a seasonal model with a 12-month holdout."
        )
    elif selected_series is not None:
        st.caption(
            f"{len(selected_series)} monthly observations available. First model fitting can take a few seconds; "
            "results are cached for this session."
        )
    st.caption("Models are fitted on monthly means of the actual dataset; no synthetic forecast values are generated.")

current_request = (selected_location, selected_parameter, int(horizon_months))

# Clear an old error if the user has changed the selection without re-running.
if not run_clicked and st.session_state.get("sarima_error_key") not in (None, current_request):
    st.session_state.pop("sarima_error", None)
    st.session_state.pop("sarima_error_key", None)

if run_clicked:
    with st.spinner(f"Fitting SARIMA model for {selected_location} · {column_label(selected_parameter)}..."):
        try:
            forecast_result = cached_sarima_forecast(
                selected_location, selected_parameter, int(horizon_months)
            )
            st.session_state["sarima_result"] = forecast_result
            st.session_state.pop("sarima_error", None)
            st.session_state.pop("sarima_error_key", None)
        except Exception as exc:
            st.session_state["sarima_error"] = str(exc)
            st.session_state["sarima_error_key"] = current_request
            st.session_state.pop("sarima_result", None)

result = st.session_state.get("sarima_result")
error_message = st.session_state.get("sarima_error")

history_preview = selected_series.tail(int(context_months)) if selected_series is not None and not selected_series.empty else pd.Series(dtype=float)

if result is None:
    ui.hero(
        "SARIMA wind forecasting",
        (
            f"Fit a seasonal ARIMA model to the monthly mean of {column_label(selected_parameter)} for "
            f"{selected_location}, inspect a genuine forecast with 95% confidence intervals, and review "
            "holdout error metrics. Choose settings in the sidebar, then run the model."
        ),
        "Time-series modelling · Monthly averages · No synthetic values",
    )

    if error_message:
        st.error(f"SARIMA fitting failed: {error_message}")

    coverage_short = (
        f"{selected_series.index[0]:%Y}–{selected_series.index[-1]:%Y}"
        if selected_series is not None and not selected_series.empty
        else "—"
    )
    coverage_help = (
        f"Monthly observations available for {selected_location}: "
        f"{selected_series.index[0]:%b %Y} – {selected_series.index[-1]:%b %Y}."
        if selected_series is not None and not selected_series.empty
        else "No monthly observations available for the current selection."
    )
    ui.metric_cards(
        [
            {"label": "Locations", "value": f"{len(cities):,}", "help": "Locations in the loaded dataset."},
            {"label": "Variables", "value": str(len(parameters)), "help": "Wind speed at 2, 10 and 50 m; power density at 10 and 50 m."},
            {"label": "Coverage", "value": coverage_short, "help": coverage_help},
            {"label": "Observations", "value": f"{len(selected_series):,}" if selected_series is not None else "—", "help": f"Monthly observations for the current selection. Minimum required: {MIN_HISTORY_MONTHS} months."},
        ]
    )
    ui.caption(
        f"Forecasting needs at least {MIN_HISTORY_MONTHS} monthly observations for a seasonal model with a 12-month holdout. "
        "Models are fitted on demand and cached for the session."
    )

    if series_error:
        st.warning(f"The selected series could not be prepared: {series_error}")
    elif selected_series is not None and not can_run:
        ui.note(
            f"{selected_location} has only {len(selected_series)} monthly observations for this variable. "
            f"At least {MIN_HISTORY_MONTHS} months are required to support a seasonal model and a 12-month holdout evaluation. "
            "Pick a location or variable with a longer record.",
            warning=True,
        )

    if len(history_preview) >= 2:
        fig_hist = go.Figure(
            go.Scatter(
                x=history_preview.index,
                y=history_preview.values,
                mode="lines+markers",
                line=dict(color=ui.PALETTE["teal"], width=2.4),
                marker=dict(size=4),
                name="Historical monthly mean",
                hovertemplate="%{x|%b %Y}: %{y:.2f}<extra></extra>",
            )
        )
        fig_hist.update_layout(
            xaxis_title="Month",
            yaxis_title=column_label(selected_parameter),
            showlegend=False,
        )
        ui.style_figure(fig_hist, height=360, legend=False, hovermode="x unified")
        fig_hist.update_xaxes(tickformat="%b %Y")
        ui.section_title(f"Historical monthly series · {selected_location}")
        ui.plotly_chart(fig_hist, key="sarima_history_preview")
        ui.caption(
            f"Monthly mean of {selected_parameter} over the last {len(history_preview)} months shown "
            f"(of {len(selected_series)} available). This is observed history, not a forecast. "
            "Press Run SARIMA forecast to fit the model and generate the future projection."
        )
    else:
        st.info("Not enough monthly observations are available to preview a historical series for this selection.")

    ui.section_title("What the forecast does")
    how_cols = st.columns(3, gap="medium")
    with how_cols[0]:
        with st.container(border=True):
            st.markdown("**1 · Monthly series**")
            st.caption("Daily NASA POWER values are aggregated to monthly means for the chosen location and variable. Short interior gaps are interpolated before fitting.")
    with how_cols[1]:
        with st.container(border=True):
            st.markdown("**2 · SARIMAX model**")
            st.caption("A small candidate list of seasonal ARIMA specifications is fitted with statsmodels; a converged model is preferred, with an honest finite-AIC fallback. AIC, BIC and order are reported.")
    with how_cols[2]:
        with st.container(border=True):
            st.markdown("**3 · Honest evaluation**")
            st.caption("The last 12 months are held out to compute MAE, RMSE and MAPE before refitting on the full series. Forecast uncertainty is shown as a 95% confidence interval.")
    with st.expander("Methodology, assumptions and limitations", expanded=False):
        st.markdown(
            f"""
            **Series construction.** For a location and target variable, daily observations are resampled to
            end-of-month means (`resample('ME').mean()`). At least **{MIN_HISTORY_MONTHS} monthly observations**
            are required. The model is fitted on the monthly series, **not** on synthetic data, and forecasts
            are made for monthly averages — not hourly or daily wind speeds.

            **Model specification.** `statsmodels` SARIMAX with a constant trend (`trend='c'`) is fitted using a
            small candidate list of seasonal ARIMA specifications. A converged specification is preferred; if
            none converge, the finite-AIC fit with the lowest AIC is used and convergence is reported honestly.
            Order, seasonal order, AIC, BIC and convergence status are displayed on the forecast page.

            **Evaluation.** Before the final fit, the last 12 months are held out. The model is fitted on the
            earlier portion and forecasts the held-out months; MAE, RMSE and MAPE are computed on that holdout.
            MAPE is calculated only over non-zero actual values. A low-error holdout on one location does not
            guarantee future accuracy.

            **Uncertainty.** Shaded bands are the model's 95% prediction intervals for the monthly mean.
            They reflect statistical model uncertainty under the fitted assumptions; they do not include
            structural uncertainty from climate variability, measurement error, or changes in the energy system.

            **Scope.** This is a statistical time-series projection from historical monthly means. It is a
            learning/exploration tool, not a bankable wind resource forecast and not a substitute for
            site measurements or operational forecasting systems.
            """
        )

else:
    res_location = result["location"]
    res_parameter = result["parameter"]
    res_horizon = int(result["horizon_months"])
    res_label = column_label(res_parameter)
    res_unit = column_unit(res_parameter)
    res_history: pd.Series = result["history"]
    res_forecast: pd.DataFrame = result["forecast"]
    metrics = result["metrics"]

    mismatch = (
        res_location != selected_location
        or res_parameter != selected_parameter
        or res_horizon != int(horizon_months)
    )
    ui.hero(
        "SARIMA wind forecast",
        (
            f"{res_label} for {res_location} · {res_horizon} months ahead with 95% confidence intervals. "
            f"Model fitted to {result['n_observations']} monthly observations "
            f"({result['history_start']:%b %Y} – {result['history_end']:%b %Y})."
        ),
        "SARIMA · Actual monthly history · Holdout evaluation",
    )

    if mismatch:
        ui.note(
            f"Showing the last generated forecast for {res_location} · {column_label(res_parameter)} · {res_horizon}-month horizon. "
            f"Your sidebar currently selects {selected_location} · {column_label(selected_parameter)} · {int(horizon_months)}-month horizon. "
            "Press **Run SARIMA forecast** to replace it with the new selection.",
            warning=True,
        )

    def _fmt(value, fmt: str) -> str:
        if value is None or (isinstance(value, float) and not np.isfinite(value)):
            return "—"
        return format(float(value), fmt)

    order = result["order"]
    seasonal_order = result["seasonal_order"]
    mae = metrics.get("mae") if metrics else None
    rmse = metrics.get("rmse") if metrics else None
    mape = metrics.get("mape") if metrics else None
    holdout_months = metrics.get("holdout_months", 0) if metrics else 0

    ui.metric_cards(
        [
            {"label": "Model order", "value": f"{order}", "help": "Non-seasonal ARIMA (p,d,q) order selected by the candidate fitting procedure."},
            {"label": "Seasonal order", "value": f"{seasonal_order}", "help": "Seasonal ARIMA (P,D,Q,s) order; s = 12 for monthly data."},
            {"label": "AIC", "value": f"{result['aic']:.1f}", "help": "Akaike information criterion of the final model fitted to all available months."},
            {"label": f"Holdout MAE ({res_unit})", "value": _fmt(mae, ".2f"), "help": f"Mean absolute error on the last {holdout_months or 12} held-out months."},
        ]
    )
    ui.metric_cards(
        [
            {"label": f"Holdout RMSE ({res_unit})", "value": _fmt(rmse, ".2f"), "help": f"Root mean squared error on the last {holdout_months or 12} held-out months."},
            {"label": "Holdout MAPE", "value": "—" if mape is None else f"{mape:.1f}%", "help": "Mean absolute percentage error over non-zero held-out values. High values indicate limited reliability."},
            {"label": "Observations", "value": f"{result['n_observations']:,}", "help": "Monthly observations used in the final fit."},
            {"label": "Converged", "value": "Yes" if result.get("converged") else ("—" if result.get("converged") is None else "No"), "help": "Whether the optimizer reported convergence for the final fit."},
        ]
    )
    ui.caption(
        f"BIC: {result['bic']:.1f} · forecast horizon: {res_horizon} months · model fitted to {res_label}."
    )

    # Chart: history tail + forecast + 95% confidence band
    hist_tail = res_history.tail(int(context_months))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist_tail.index,
            y=hist_tail.values,
            mode="lines",
            name="Historical mean",
            line=dict(color=ui.PALETTE["teal"], width=2.4),
            hovertemplate="%{x|%b %Y}: %{y:.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=res_forecast["date"],
            y=res_forecast["lower_95"],
            mode="lines",
            line=dict(width=0),
            hoverinfo="skip",
            showlegend=False,
            name="Lower 95% CI",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=res_forecast["date"],
            y=res_forecast["upper_95"],
            mode="lines",
            line=dict(width=1.2, color="rgba(245, 158, 11, 0.7)", dash="dot"),
            fill="tonexty",
            fillcolor="rgba(245, 158, 11, 0.16)",
            name="95% CI",
            hoverinfo="skip",
            showlegend=True,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=res_forecast["date"],
            y=res_forecast["forecast"],
            mode="lines+markers",
            name="SARIMA forecast",
            line=dict(color=ui.PALETTE["amber"], width=2.6, dash="dash"),
            marker=dict(size=5, color=ui.PALETTE["amber"]),
            hovertemplate="%{x|%b %Y}: %{y:.2f} " + res_unit + "<extra></extra>",
        )
    )
    split_x = result["history_end"]
    fig.add_shape(
        type="line", x0=split_x, x1=split_x, y0=0, y1=1, yref="paper",
        line=dict(color="rgba(148,163,184,0.65)", width=1.2, dash="dot"),
    )
    fig.add_annotation(
        x=split_x, y=1.03, yref="paper", text="Forecast →", showarrow=False,
        font=dict(size=11, color="#94a3b8"), xanchor="left",
    )
    fig.update_layout(
        xaxis_title="Month",
        yaxis_title=res_label,
    )
    ui.style_figure(fig, height=480, legend=True, hovermode="x unified")
    fig.update_xaxes(tickformat="%b %Y", nticks=9)
    ui.section_title(f"Forecast · {res_location} · {column_label(res_parameter)}")
    ui.plotly_chart(fig, key="sarima_forecast_chart")
    ui.caption(
        f"Solid teal line: observed monthly mean ({len(hist_tail)} months shown). Dashed amber line: SARIMA forecast for the next "
        f"{res_horizon} months. Shaded band: model 95% prediction interval. Units: {res_unit}."
    )

    table_col, summary_col = st.columns([1.15, 1.0], gap="large")
    with table_col:
        ui.section_title("Monthly forecast table")
        forecast_table = build_forecast_table(result)
        display_table = forecast_table.copy()
        for col in ["Forecast", "Lower 95% CI", "Upper 95% CI"]:
            display_table[col] = pd.to_numeric(display_table[col], errors="coerce").round(2)
        st.dataframe(
            display_table,
            width="stretch",
            hide_index=True,
            key="sarima_forecast_table",
        )
        export_df = res_forecast.copy()
        export_df["date"] = pd.to_datetime(export_df["date"]).dt.strftime("%Y-%m-%d")
        csv_bytes, csv_mime, csv_ext = export_dataframe(export_df, "CSV")
        safe_loc = res_location.lower().replace(" ", "_").replace("/", "_")
        st.download_button(
            f"Download {res_horizon}-month forecast (CSV)",
            data=csv_bytes,
            file_name=f"sarima_forecast_{safe_loc}_{res_parameter}.{csv_ext}",
            mime=csv_mime,
            key="sarima_download_forecast",
            width="stretch",
        )
        ui.caption(f"Values in {res_unit}; confidence bounds are the model's 95% prediction interval for each future monthly mean.")

    with summary_col:
        ui.section_title("Model summary")
        first_val = float(res_forecast["forecast"].iloc[0])
        last_val = float(res_forecast["forecast"].iloc[-1])
        mean_val = float(res_forecast["forecast"].mean())
        width_first = float(res_forecast["upper_95"].iloc[0] - res_forecast["lower_95"].iloc[0])
        width_last = float(res_forecast["upper_95"].iloc[-1] - res_forecast["lower_95"].iloc[-1])
        hist_last = float(res_history.iloc[-1])
        change_pct = (mean_val - hist_last) / abs(hist_last) * 100 if abs(hist_last) > 1e-9 else float("nan")
        change_label = f"{change_pct:+.1f}%" if np.isfinite(change_pct) else "—"
        with st.container(border=True):
            st.markdown("**Forecast at a glance**")
            st.markdown(
                f"""
                - Last observed monthly mean: **{hist_last:.2f} {res_unit}** ({result['history_end']:%b %Y})
                - First forecast month: **{first_val:.2f} {res_unit}** ({res_forecast['date'].iloc[0]:%b %Y})
                - Final forecast month: **{last_val:.2f} {res_unit}** ({res_forecast['date'].iloc[-1]:%b %Y})
                - Mean of forecast horizon: **{mean_val:.2f} {res_unit}** ({change_label} vs last observed month)
                - 95% interval width: **{width_first:.2f} → {width_last:.2f} {res_unit}** from first to final horizon month
                """
            )
            st.caption(
                "The forecast mean is a statistical projection of monthly means. A widening interval reflects increasing uncertainty with lead time."
            )
        with st.expander("Model diagnostics & data window", expanded=False):
            r2 = metrics.get("mape") if metrics else None
            st.markdown(
                f"""
                - **Final model:** `SARIMAX{tuple(order)} × {tuple(seasonal_order)}` with constant trend
                - **AIC / BIC:** {result['aic']:.2f} / {result['bic']:.2f}
                - **Log-likelihood:** {result['log_likelihood']:.2f}
                - **Observations used:** {result['n_observations']:,} monthly values
                - **History range:** {result['history_start']:%b %Y} – {result['history_end']:%b %Y}
                - **Holdout:** last {holdout_months or 0} months; MAE {_fmt(mae, '.2f')} {res_unit}, RMSE {_fmt(rmse, '.2f')} {res_unit}, MAPE {'—' if r2 is None else f'{r2:.1f}%'}
                - **Convergence reported:** {'Yes' if result.get('converged') else ('Unknown' if result.get('converged') is None else 'No')}
                """
            )
            if mape is not None and mape > 20:
                st.warning(
                    f"Holdout MAPE is {mape:.1f}%, which is high. Treat the forecast as an exploratory statistical projection rather than a precise operational prediction."
                )
            st.caption(
                "Holdout metrics are measured on the last 12 months before the final refit. They are performance diagnostics for this series, not a guarantee of future accuracy."
            )

    with st.expander("Methodology & limitations for this forecast", expanded=False):
        st.markdown(
            """
            **What is being forecast.** Monthly means of the selected variable, aggregated from daily NASA POWER values for the selected location.
            The model is a seasonal ARIMA (SARIMAX) fitted with `statsmodels`; it captures autocorrelation and repeating seasonal structure in the historical monthly series.

            **How to read the chart.** The teal line is observed history (last N months selected on the sidebar). The dashed amber line is the forecast mean for future months after the last observed month. The shaded area is the 95% prediction interval from the fitted model. Wider intervals mean more uncertainty.

            **Evaluation.** Before fitting the final model on all available months, the last 12 months are held out and predicted. MAE, RMSE and MAPE are computed against those held-out observations. MAPE is omitted when actual values are zero or non-finite.

            **Important limits.** Monthly averaging smooths out daily and hourly wind variability. SARIMA assumes a stable linear/seasonal structure estimated from the past; it cannot anticipate unusual weather, measurement changes, climate regime shifts or site changes. Forecast error can be large for wind variables. This tool is for statistical exploration and learning; do not use it as a bankable energy-yield or operational forecasting system.
            """
        )

ui.render_footer("NASA POWER daily data · SARIMA Forecasting")
