"""Genuine SARIMA forecasting on monthly wind series.

Models are fitted on demand from the actual dataset (not synthetic values) and
cached by Streamlit. Performance metrics come from a rolling holdout of the
last 12 months for the selected location and parameter.
"""
from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tools.sm_exceptions import ConvergenceWarning
except Exception:  # pragma: no cover
    SARIMAX = None
    ConvergenceWarning = Warning

from utils.data_loader import prepare_monthly_series, load_wind_data

MIN_HISTORY_MONTHS = 36
HOLDOUT_MONTHS = 12
CANDIDATE_ORDERS: List[Tuple[Tuple[int, int, int], Tuple[int, int, int, int]]] = [
    ((1, 1, 1), (0, 1, 1, 12)),
    ((1, 1, 1), (1, 1, 1, 12)),
    ((1, 1, 0), (0, 1, 1, 12)),
    ((0, 1, 1), (1, 1, 0, 12)),
    ((1, 1, 1), (0, 0, 1, 12)),
    ((1, 1, 1), (0, 1, 0, 12)),
    ((1, 1, 1), (0, 0, 0, 12)),
    ((1, 1, 1), (0, 0, 0, 0)),
]


def _fit_model(series: pd.Series, order, seasonal_order):
    if SARIMAX is None:
        raise RuntimeError("statsmodels is not installed — install requirements.txt to enable forecasting.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        warnings.simplefilter("ignore", category=UserWarning)
        model = SARIMAX(
            series.astype(float),
            order=order,
            seasonal_order=seasonal_order,
            trend="c",
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        result = model.fit(disp=False, maxiter=120)
    if not np.isfinite(result.aic):
        raise RuntimeError("Model fit produced a non-finite AIC")
    return result


def _fit_first_success(series: pd.Series):
    """Prefer a converged candidate; fall back to the lowest-AIC finite fit."""
    last_error: Optional[Exception] = None
    fallback = None
    fallback_aic = float("inf")
    for order, seasonal_order in CANDIDATE_ORDERS:
        try:
            result = _fit_model(series, order, seasonal_order)
        except Exception as exc:  # try the next model specification
            last_error = exc
            continue
        try:
            converged = bool(result.mle_retvals.get("converged"))
        except Exception:
            converged = False
        if converged:
            return result, order, seasonal_order
        if result.aic < fallback_aic:
            fallback = (result, order, seasonal_order)
            fallback_aic = result.aic
    if fallback is not None:
        return fallback
    raise RuntimeError(f"All SARIMA specifications failed to fit: {last_error}")


def _safe_mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    mask = np.isfinite(actual) & np.isfinite(predicted) & (np.abs(actual) > 1e-6)
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100.0)


def _holdout_metrics(series: pd.Series, order, seasonal_order) -> Dict[str, Optional[float]]:
    if len(series) < HOLDOUT_MONTHS + 12:
        return {"mae": None, "rmse": None, "mape": None, "holdout_months": 0}
    train = series.iloc[:-HOLDOUT_MONTHS]
    test = series.iloc[-HOLDOUT_MONTHS:]
    try:
        result = _fit_model(train, order, seasonal_order)
        forecast = result.get_forecast(steps=HOLDOUT_MONTHS).predicted_mean
        pred = np.asarray(forecast, dtype=float)
        actual = np.asarray(test, dtype=float)
        errors = actual - pred
        mae = float(np.mean(np.abs(errors)))
        rmse = float(np.sqrt(np.mean(errors ** 2)))
        mape = _safe_mape(actual, pred)
        return {
            "mae": mae,
            "rmse": rmse,
            "mape": mape if np.isfinite(mape) else None,
            "holdout_months": HOLDOUT_MONTHS,
        }
    except Exception:
        return {"mae": None, "rmse": None, "mape": None, "holdout_months": 0}


def _continuous_monthly(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce").dropna().astype(float).sort_index()
    if not isinstance(s.index, pd.DatetimeIndex):
        raise ValueError("Forecast series must have a DatetimeIndex")
    if s.index.has_duplicates:
        s = s.groupby(level=0).mean()
    s = s.sort_index().asfreq("ME")
    if s.isna().any():
        s = s.interpolate(method="time").ffill().bfill()
    return s


def fit_sarima_forecast(
    series: pd.Series,
    location: str,
    parameter: str,
    horizon_months: int = 6,
) -> Dict[str, object]:
    """Fit SARIMAX on a monthly series and return forecast, CI and real metrics."""
    horizon_months = int(horizon_months)
    if not 1 <= horizon_months <= 36:
        raise ValueError("Forecast horizon must be between 1 and 36 months")
    series = _continuous_monthly(series)
    if len(series) < MIN_HISTORY_MONTHS:
        raise ValueError(
            f"Not enough history for {location}: {len(series)} monthly observations "
            f"(requires at least {MIN_HISTORY_MONTHS} months for a stable seasonal model)."
        )

    full_result, order, seasonal_order = _fit_first_success(series)
    metrics = _holdout_metrics(series, order, seasonal_order)

    forecast_obj = full_result.get_forecast(steps=horizon_months)
    mean = np.asarray(forecast_obj.predicted_mean, dtype=float)
    conf = forecast_obj.conf_int(alpha=0.05)
    try:
        lower = np.asarray(conf.iloc[:, 0], dtype=float)
        upper = np.asarray(conf.iloc[:, 1], dtype=float)
    except Exception:
        arr = np.asarray(conf, dtype=float)
        lower, upper = arr[:, 0], arr[:, 1]

    mean = np.nan_to_num(np.clip(mean, 0.0, None), nan=0.0)
    lower = np.nan_to_num(np.clip(lower, 0.0, None), nan=0.0)
    upper = np.nan_to_num(np.maximum(upper, mean), nan=mean.max() if len(mean) else 0.0)

    forecast_dates = pd.date_range(
        start=series.index[-1] + pd.offsets.MonthEnd(1),
        periods=horizon_months,
        freq="ME",
    )
    forecast_df = pd.DataFrame(
        {
            "date": forecast_dates,
            "forecast": mean,
            "lower_95": lower,
            "upper_95": upper,
        }
    )
    converged = None
    try:
        converged = bool(full_result.mle_retvals.get("converged"))
    except Exception:
        converged = None

    return {
        "location": location,
        "parameter": parameter,
        "horizon_months": horizon_months,
        "order": tuple(order),
        "seasonal_order": tuple(seasonal_order),
        "aic": float(full_result.aic),
        "bic": float(full_result.bic),
        "log_likelihood": float(full_result.llf),
        "converged": converged,
        "n_observations": int(len(series)),
        "history_start": series.index[0],
        "history_end": series.index[-1],
        "history": series.copy(),
        "forecast": forecast_df,
        "metrics": metrics,
    }


def build_forecast_table(result: Dict[str, object]) -> pd.DataFrame:
    forecast_df: pd.DataFrame = result["forecast"]  # type: ignore[assignment]
    table = forecast_df.copy()
    table["date"] = pd.to_datetime(table["date"]).dt.strftime("%b %Y")
    table["month"] = pd.to_datetime(forecast_df["date"]).dt.strftime("%Y-%m")
    table = table.rename(
        columns={
            "date": "Month",
            "forecast": "Forecast",
            "lower_95": "Lower 95% CI",
            "upper_95": "Upper 95% CI",
        }
    )
    return table[["Month", "Forecast", "Lower 95% CI", "Upper 95% CI"]]


@st.cache_data(ttl=1800, show_spinner=False)
def cached_sarima_forecast(
    location: str, parameter: str, horizon_months: int
) -> Dict[str, object]:
    """Cached forecast entry point using the shared dataset."""
    df = load_wind_data()
    series = prepare_monthly_series(df, location, parameter)
    return fit_sarima_forecast(series, location, parameter, horizon_months)
