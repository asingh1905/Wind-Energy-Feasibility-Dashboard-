"""Dataset loading, validation, filtering and quality helpers for the Wind Dashboard."""
from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_CANDIDATES = (
    ROOT_DIR / "data" / "selected_cities" / "selected_cities_310825.csv.gz",
    ROOT_DIR / "data" / "selected_cities" / "selected_cities_310825.csv",
)

WIND_HEIGHTS = ("2m", "10m", "50m")
WIND_PARAMETERS = [
    "wind_speed_2m",
    "wind_speed_10m",
    "wind_speed_50m",
    "wind_power_density_10m",
    "wind_power_density_50m",
]
HEIGHT_OPTIONS = ["2m", "10m", "50m"]

RESOURCE_ORDER = ["Poor", "Marginal", "Fair", "Good", "Excellent", "Outstanding"]
RESOURCE_DEFINITIONS = [
    ("Excellent", "≥ 7.0 m/s and ≥ 500 W/m²"),
    ("Good", "≥ 6.0 m/s and ≥ 300 W/m²"),
    ("Fair", "≥ 5.0 m/s and ≥ 200 W/m²"),
    ("Marginal", "≥ 4.0 m/s"),
    ("Poor", "< 4.0 m/s"),
]
TURBINE_STATUS_ORDER = ["Operating", "Below cut-in", "Above cut-out"]

REQUIRED_COLUMNS = ["date", "location", "wind_speed_2m", "wind_speed_10m", "wind_speed_50m"]

_NUMERIC_COLUMNS = [
    "wind_speed_2m", "wind_speed_10m", "wind_speed_50m",
    "wind_speed_2m_max", "wind_speed_10m_max", "wind_speed_50m_max",
    "wind_speed_2m_min", "wind_speed_10m_min", "wind_speed_50m_min",
    "wind_direction_10m", "wind_direction_50m",
    "temperature_2m", "surface_pressure", "relative_humidity_2m", "precipitation",
    "latitude", "longitude", "air_density",
    "wind_power_density_10m", "wind_power_density_50m",
    "month", "year",
]

_PARAM_LABELS = {
    "wind_speed_2m": "Wind speed · 2 m (m/s)",
    "wind_speed_10m": "Wind speed · 10 m (m/s)",
    "wind_speed_50m": "Wind speed · 50 m (m/s)",
    "wind_speed_10m_max": "Max wind speed · 10 m (m/s)",
    "wind_speed_10m_min": "Min wind speed · 10 m (m/s)",
    "wind_speed_50m_max": "Max wind speed · 50 m (m/s)",
    "wind_speed_50m_min": "Min wind speed · 50 m (m/s)",
    "wind_power_density_10m": "Power density · 10 m (W/m²)",
    "wind_power_density_50m": "Power density · 50 m (W/m²)",
}

_PARAM_UNITS = {
    "wind_power_density_10m": "W/m²",
    "wind_power_density_50m": "W/m²",
}


def _resolve_data_path(file_path: Optional[str] = None) -> Path:
    env_path = os.environ.get("WIND_DATA_PATH", "").strip()
    if file_path:
        candidates = [Path(file_path)]
    elif env_path:
        candidates = [Path(env_path)]
    else:
        candidates = list(DEFAULT_DATA_CANDIDATES)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Wind dataset not found. Looked for: "
        + ", ".join(str(p) for p in candidates)
        + ". Set WIND_DATA_PATH or place the NASA POWER CSV in data/selected_cities/."
    )


def classify_wind_resource_array(wind_speed: np.ndarray, power_density: np.ndarray) -> np.ndarray:
    """Per-row wind resource class using the dataset's documented thresholds."""
    ws = np.asarray(wind_speed, dtype=float)
    wpd = np.asarray(power_density, dtype=float)
    return np.select(
        [
            (ws >= 7.0) & (wpd >= 500.0),
            (ws >= 6.0) & (wpd >= 300.0),
            (ws >= 5.0) & (wpd >= 200.0),
            ws >= 4.0,
        ],
        ["Excellent", "Good", "Fair", "Marginal"],
        default="Poor",
    )


def turbine_status_array(wind_speed: np.ndarray, cut_in: float = 3.0, cut_out: float = 25.0) -> np.ndarray:
    ws = np.asarray(wind_speed, dtype=float)
    return np.select(
        [ws < cut_in, ws > cut_out],
        ["Below cut-in", "Above cut-out"],
        default="Operating",
    )


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={c: str(c).strip().lstrip("\ufeff") for c in df.columns})
    if "name" in df.columns and "location" not in df.columns:
        df = df.rename(columns={"name": "location"})
    return df


@st.cache_data(ttl=3600, show_spinner="Loading validated wind dataset…")
def load_wind_data(file_path: Optional[str] = None) -> pd.DataFrame:
    """Load and validate the daily wind dataset.

    Returns a cleaned dataframe with parsed dates, numeric columns, and derived
    time/resource columns. Raises a descriptive exception if the file is missing
    or the schema is invalid.
    """
    path = _resolve_data_path(file_path)
    df = pd.read_csv(path, low_memory=False)
    df = _normalise_columns(df)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Wind dataset is missing required columns: {', '.join(missing)}")

    df["location"] = df["location"].astype("string").str.strip()
    raw_date = df["date"].astype("string").str.strip()
    parsed = pd.to_datetime(raw_date, format="%d-%m-%Y", errors="coerce")
    remaining = parsed.isna()
    if remaining.any():
        parsed.loc[remaining] = pd.to_datetime(raw_date[remaining], errors="coerce", dayfirst=True)
    df["date"] = parsed
    df = df.dropna(subset=["date", "location"])
    df = df[df["location"].str.len() > 0]
    df = df.drop_duplicates(subset=["location", "date"], keep="first")

    for col in _NUMERIC_COLUMNS:
        if col in df.columns:
            series = pd.to_numeric(df[col], errors="coerce")
            if col.startswith(("wind_speed_", "wind_power_density_")):
                series = series.where(series >= 0)
            elif col == "air_density":
                series = series.where(series > 0)
            elif col.startswith("wind_direction_"):
                series = series.where(series >= 0) % 360
            df[col] = series.astype("float32")

    # Rebuild stable date parts from the parsed date (avoids stale CSV columns).
    df["year"] = df["date"].dt.year.astype("int16")
    df["month"] = df["date"].dt.month.astype("int8")
    month_to_season = {
        12: "Winter", 1: "Winter", 2: "Winter",
        3: "Spring", 4: "Spring", 5: "Spring",
        6: "Summer", 7: "Summer", 8: "Summer",
        9: "Autumn", 10: "Autumn", 11: "Autumn",
    }
    df["season"] = df["month"].map(month_to_season).fillna("Unknown")

    # Air density fallback from pressure (kPa) and temperature (°C) if missing.
    if "air_density" not in df.columns or df["air_density"].isna().all():
        if {"temperature_2m", "surface_pressure"}.issubset(df.columns):
            temp_k = df["temperature_2m"] + 273.15
            calc = df["surface_pressure"] * 1000.0 / (287.05 * temp_k)
            df["air_density"] = calc.where((calc > 0.5) & (calc < 1.6))

    # Derived power density / class / turbine status fallbacks for 10 m & 50 m.
    for height in ("10m", "50m"):
        speed_col = f"wind_speed_{height}"
        pd_col = f"wind_power_density_{height}"
        class_col = f"wind_resource_class_{height}"
        status_col = f"turbine_operational_{height}"
        if pd_col not in df.columns and "air_density" in df.columns:
            df[pd_col] = (0.5 * df["air_density"] * (df[speed_col] ** 3)).astype("float32")
        if class_col not in df.columns and pd_col in df.columns:
            df[class_col] = classify_wind_resource_array(df[speed_col].to_numpy(), df[pd_col].to_numpy())
        if status_col not in df.columns:
            df[status_col] = turbine_status_array(df[speed_col].to_numpy())
        if class_col in df.columns:
            df[class_col] = pd.Categorical(df[class_col], categories=RESOURCE_ORDER)
        if status_col in df.columns:
            df[status_col] = pd.Categorical(df[status_col], categories=TURBINE_STATUS_ORDER)

    df["location"] = df["location"].astype("category")
    df["season"] = pd.Categorical(
        df["season"], categories=["Winter", "Spring", "Summer", "Autumn"]
    )
    df = df.sort_values(["location", "date"], kind="mergesort").reset_index(drop=True)
    df.attrs["source_path"] = str(path)
    return df


def get_location_list(df: pd.DataFrame) -> List[str]:
    if df.empty or "location" not in df.columns:
        return []
    return sorted(df["location"].dropna().astype(str).unique().tolist())


def get_available_years(df: pd.DataFrame) -> List[int]:
    if df.empty or "year" not in df.columns:
        return []
    return sorted(int(y) for y in pd.to_numeric(df["year"], errors="coerce").dropna().unique())


def get_available_heights(df: pd.DataFrame) -> List[str]:
    return [h for h in HEIGHT_OPTIONS if f"wind_speed_{h}" in df.columns]


def get_analysis_parameters(df: pd.DataFrame) -> List[str]:
    return [p for p in WIND_PARAMETERS if p in df.columns]


def column_label(column: str) -> str:
    return _PARAM_LABELS.get(column, column.replace("_", " ").title())


def column_unit(column: str) -> str:
    return _PARAM_UNITS.get(column, "m/s")


def speed_column(height: str, statistic: str = "Average") -> str:
    base = f"wind_speed_{height}"
    if statistic == "Average":
        return base
    suffix = {"Maximum": "_max", "Minimum": "_min"}.get(statistic)
    return f"{base}{suffix}" if suffix else base


def filter_data_by_location(df: pd.DataFrame, location: str) -> pd.DataFrame:
    return df[df["location"] == location].copy()


def filter_data_by_date_range(
    df: pd.DataFrame, start_date: object, end_date: object
) -> pd.DataFrame:
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    return df[(df["date"] >= start) & (df["date"] <= end)].copy()


def get_data_quality(df: pd.DataFrame) -> Dict[str, object]:
    if df.empty:
        return {
            "rows": 0, "cities": 0, "columns": 0, "start": None, "end": None,
            "years": 0, "missing_cells": 0, "missing_pct": 0.0, "completeness_pct": 0.0,
            "duplicates": 0, "short_cities": 0, "min_rows_per_city": 0, "max_rows_per_city": 0,
        }
    rows, cols = df.shape
    missing = int(df.isna().sum().sum())
    total = max(1, rows * cols)
    counts = df.groupby("location", observed=True).size()
    return {
        "rows": int(rows),
        "cities": int(df["location"].nunique()),
        "columns": int(cols),
        "start": df["date"].min(),
        "end": df["date"].max(),
        "years": int(df["year"].dropna().nunique()),
        "missing_cells": missing,
        "missing_pct": round(missing / total * 100, 3),
        "completeness_pct": round((1 - missing / total) * 100, 3),
        "duplicates": int(df.duplicated(subset=["location", "date"]).sum()),
        "short_cities": int((counts < 365).sum()),
        "min_rows_per_city": int(counts.min()) if len(counts) else 0,
        "max_rows_per_city": int(counts.max()) if len(counts) else 0,
    }


def calculate_wind_statistics(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    stats: Dict[str, Dict[str, float]] = {}
    for height in WIND_HEIGHTS:
        wind_col = f"wind_speed_{height}"
        if wind_col not in df.columns:
            continue
        wind_data = pd.to_numeric(df[wind_col], errors="coerce").dropna()
        if wind_data.empty:
            continue
        mean = float(wind_data.mean())
        stats[height] = {
            "mean": mean,
            "median": float(wind_data.median()),
            "std": float(wind_data.std()),
            "min": float(wind_data.min()),
            "max": float(wind_data.max()),
            "percentile_25": float(wind_data.quantile(0.25)),
            "percentile_75": float(wind_data.quantile(0.75)),
            "coefficient_of_variation": (float(wind_data.std()) / mean) if mean else 0.0,
        }
    return stats


def prepare_monthly_series(
    df: pd.DataFrame, location: str, parameter: str
) -> pd.Series:
    """Monthly mean series for a location/parameter (used by forecasting)."""
    if parameter not in df.columns:
        raise ValueError(f"Column {parameter} not found in data")
    subset = df.loc[df["location"] == location, ["date", parameter]].dropna(subset=["date", parameter])
    if subset.empty:
        raise ValueError(f"No valid {parameter} observations for {location}")
    series = (
        subset.set_index("date")[parameter]
        .astype(float)
        .sort_index()
        .resample("ME")
        .mean()
        .dropna()
    )
    return series


def prepare_data_for_sarima(df: pd.DataFrame, location: str, wind_height: str = "10m") -> pd.Series:
    """Backward-compatible helper returning the monthly wind-speed series."""
    return prepare_monthly_series(df, location, f"wind_speed_{wind_height}")


def export_dataframe(df: pd.DataFrame, file_format: str) -> Tuple[bytes, str, str]:
    """Serialize a dataframe for download. Returns (bytes, mime type, extension)."""
    fmt = (file_format or "CSV").upper()
    export_df = df.copy()
    datetime_cols = [c for c in export_df.columns if pd.api.types.is_datetime64_any_dtype(export_df[c])]
    for col in datetime_cols:
        export_df[col] = export_df[col].dt.strftime("%Y-%m-%d")
    if fmt == "CSV":
        return export_df.to_csv(index=False).encode("utf-8"), "text/csv", "csv"
    if fmt == "EXCEL":
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            export_df.to_excel(writer, sheet_name="Wind_Data", index=False)
        return (
            buffer.getvalue(),
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "xlsx",
        )
    if fmt == "JSON":
        payload = export_df.to_json(orient="records", date_format="iso", force_ascii=False)
        return payload.encode("utf-8"), "application/json", "json"
    raise ValueError(f"Unsupported export format: {file_format}")
