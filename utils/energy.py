"""Wind energy physics and annual production estimates.

The turbine model here is a transparent screening-level approximation, not a
manufacturer power curve or a bankable yield assessment. It uses:
  * an empirical wind-profile power law to extrapolate to hub height;
  * an air-density correction v_eff = v * (rho / 1.225)^(1/3);
  * a cubic ramp between cut-in and rated wind speed, capped at rated power,
    with zero output below cut-in and at/above cut-out;
  * daily mean power x 24 h for daily energy, annualised to 8760 h/year.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

STANDARD_AIR_DENSITY = 1.225

TERRAIN_ALPHA = {
    "Open water / coastal": 0.10,
    "Open flat terrain": 0.14,
    "Rough / hilly terrain": 0.20,
    "Forest / urban": 0.25,
}

TURBINE_SPECS: Dict[str, Dict[str, float]] = {
    "1.5 MW": {
        "rated_power_kw": 1500.0,
        "rotor_diameter_m": 82.0,
        "hub_height_m": 80.0,
        "cut_in_ms": 3.0,
        "rated_speed_ms": 12.0,
        "cut_out_ms": 25.0,
    },
    "2.0 MW": {
        "rated_power_kw": 2000.0,
        "rotor_diameter_m": 90.0,
        "hub_height_m": 85.0,
        "cut_in_ms": 3.0,
        "rated_speed_ms": 12.5,
        "cut_out_ms": 25.0,
    },
    "3.0 MW": {
        "rated_power_kw": 3000.0,
        "rotor_diameter_m": 112.0,
        "hub_height_m": 90.0,
        "cut_in_ms": 3.0,
        "rated_speed_ms": 13.0,
        "cut_out_ms": 25.0,
    },
}


def height_to_metres(height: float | str) -> float:
    if isinstance(height, str):
        text = height.strip().lower().replace("meters", "").replace("meter", "")
        text = text.replace("m", "").strip()
        value = float(text)
    else:
        value = float(height)
    if value <= 0 or not np.isfinite(value):
        raise ValueError(f"Invalid height: {height!r}")
    return value


def extrapolate_wind_speed(
    wind_speed: np.ndarray | float,
    from_height: float | str,
    to_height: float | str,
    alpha: float = 0.14,
) -> np.ndarray:
    """Power-law wind profile: v2 = v1 * (z2 / z1) ** alpha."""
    v = np.asarray(wind_speed, dtype=float)
    z1 = height_to_metres(from_height)
    z2 = height_to_metres(to_height)
    if not (0.0 <= alpha <= 0.6):
        raise ValueError("The wind shear exponent (alpha) must be between 0 and 0.6")
    factor = (z2 / z1) ** float(alpha)
    extrapolated = np.maximum(v, 0.0) * factor
    extrapolated = np.where(np.isfinite(v), extrapolated, np.nan)
    return np.clip(extrapolated, 0.0, 60.0)


def turbine_power_kw(
    wind_speed: np.ndarray | float,
    spec: Dict[str, float] | str,
    air_density: Optional[np.ndarray | float] = None,
    use_density: bool = True,
) -> np.ndarray:
    """Simplified turbine power curve in kW with optional air-density correction."""
    if isinstance(spec, str):
        spec = TURBINE_SPECS[spec]
    v = np.asarray(wind_speed, dtype=float)
    cut_in = float(spec["cut_in_ms"])
    rated_speed = float(spec["rated_speed_ms"])
    cut_out = float(spec["cut_out_ms"])
    rated_kw = float(spec["rated_power_kw"])

    if use_density:
        rho = (
            np.full_like(v, STANDARD_AIR_DENSITY, dtype=float)
            if air_density is None
            else np.broadcast_to(np.asarray(air_density, dtype=float), v.shape).astype(float)
        )
        rho = np.where(np.isfinite(rho) & (rho > 0.5) & (rho < 1.6), rho, STANDARD_AIR_DENSITY)
        v_effective = np.maximum(v, 0.0) * (rho / STANDARD_AIR_DENSITY) ** (1.0 / 3.0)
    else:
        v_effective = np.maximum(v, 0.0)

    output = np.zeros_like(v, dtype=float)
    active = (v_effective >= cut_in) & (v_effective < cut_out)
    ramp = active & (v_effective < rated_speed)
    if ramp.any():
        denom = rated_speed ** 3 - cut_in ** 3
        ratio = (v_effective[ramp] ** 3 - cut_in ** 3) / denom
        output[ramp] = rated_kw * np.clip(ratio, 0.0, 1.0)
    output[active & (v_effective >= rated_speed)] = rated_kw
    output = np.where(np.isfinite(v), output, np.nan)
    return output


def turbine_power_curve_data(
    spec_name: str = "2.0 MW",
    max_speed: float = 26.0,
    air_density: float = STANDARD_AIR_DENSITY,
    use_density: bool = True,
) -> pd.DataFrame:
    speeds = np.linspace(0.0, max_speed, 261)
    power = turbine_power_kw(speeds, TURBINE_SPECS[spec_name], air_density, use_density)
    return pd.DataFrame({"wind_speed_ms": speeds, "power_kw": power})


def turbine_spec_table() -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for name, spec in TURBINE_SPECS.items():
        swept_area = float(np.pi * (spec["rotor_diameter_m"] / 2.0) ** 2)
        specific_power = spec["rated_power_kw"] * 1000.0 / swept_area
        rows.append(
            {
                "Model": name,
                "Rated power (MW)": spec["rated_power_kw"] / 1000.0,
                "Rotor diameter (m)": spec["rotor_diameter_m"],
                "Swept area (m²)": round(swept_area, 0),
                "Hub height (m)": spec["hub_height_m"],
                "Cut-in (m/s)": spec["cut_in_ms"],
                "Rated speed (m/s)": spec["rated_speed_ms"],
                "Cut-out (m/s)": spec["cut_out_ms"],
                "Specific power (W/m²)": round(specific_power, 1),
            }
        )
    return pd.DataFrame(rows)


def _loss_factor(availability_pct: float, wake_loss_pct: float, other_loss_pct: float) -> float:
    availability = np.clip(float(availability_pct) / 100.0, 0.0, 1.0)
    wake = np.clip(float(wake_loss_pct) / 100.0, 0.0, 1.0)
    other = np.clip(float(other_loss_pct) / 100.0, 0.0, 1.0)
    return float(availability * (1.0 - wake) * (1.0 - other))


def estimate_city_production(
    city_df: pd.DataFrame,
    wind_column: str,
    turbine_name: str = "2.0 MW",
    n_turbines: int = 20,
    measurement_height: float | str = "50m",
    terrain: str | float = "Open flat terrain",
    use_density: bool = True,
    availability_pct: float = 100.0,
    wake_loss_pct: float = 0.0,
    other_loss_pct: float = 0.0,
) -> Optional[Dict[str, object]]:
    """Estimate average power, capacity factor and annual energy for one location."""
    spec = TURBINE_SPECS[turbine_name]
    if isinstance(terrain, str):
        alpha = TERRAIN_ALPHA[terrain] if terrain in TERRAIN_ALPHA else float(terrain)
    else:
        alpha = float(terrain)
    n_turbines = max(1, int(n_turbines))

    required = ["date", wind_column]
    if any(c not in city_df.columns for c in required):
        return None
    keep_columns = ["date", wind_column]
    if "location" in city_df.columns:
        keep_columns.append("location")
    subset = city_df[keep_columns].copy()
    subset[wind_column] = pd.to_numeric(subset[wind_column], errors="coerce")
    subset = subset.dropna(subset=["date", wind_column]).drop_duplicates(subset=["date"], keep="last")
    subset = subset.sort_values("date")
    if subset.empty:
        return None

    rho_series = None
    if use_density:
        if "air_density" in city_df.columns:
            rho_series = pd.to_numeric(city_df["air_density"], errors="coerce").reindex(subset.index)
        if rho_series is None or rho_series.isna().all():
            rho_series = pd.Series(STANDARD_AIR_DENSITY, index=subset.index, dtype=float)

    measured_speed = subset[wind_column].to_numpy(dtype=float)
    hub_speed = extrapolate_wind_speed(
        measured_speed,
        measurement_height,
        spec["hub_height_m"],
        alpha=float(alpha),
    )
    rho_values = (
        rho_series.to_numpy(dtype=float)
        if rho_series is not None
        else np.full_like(hub_speed, STANDARD_AIR_DENSITY)
    )
    power_per_turbine_kw = turbine_power_kw(
        hub_speed, spec, air_density=rho_values, use_density=use_density
    )
    loss_factor = _loss_factor(availability_pct, wake_loss_pct, other_loss_pct)
    installed_capacity_mw = spec["rated_power_kw"] * n_turbines / 1000.0
    farm_power_mw = np.nan_to_num(power_per_turbine_kw, nan=0.0) * n_turbines / 1000.0 * loss_factor

    valid_days = len(subset)
    avg_power_mw = float(np.mean(farm_power_mw))
    max_power_mw = float(np.max(farm_power_mw))
    annual_energy_mwh = avg_power_mw * 8760.0
    capacity_factor_pct = (
        avg_power_mw / installed_capacity_mw * 100.0 if installed_capacity_mw > 0 else 0.0
    )
    equivalent_full_load_hours = annual_energy_mwh / installed_capacity_mw if installed_capacity_mw > 0 else 0.0

    daily = subset[["date"]].copy()
    daily["wind_speed_measured_ms"] = measured_speed
    daily["wind_speed_hub_ms"] = hub_speed
    daily["power_mw"] = farm_power_mw
    daily["energy_mwh"] = farm_power_mw * 24.0

    daily["month"] = daily["date"].dt.month
    monthly = (
        daily.groupby("month", observed=True)
        .agg(
            avg_speed_hub_ms=("wind_speed_hub_ms", "mean"),
            avg_power_mw=("power_mw", "mean"),
            energy_mwh=("energy_mwh", "sum"),
            days=("power_mw", "size"),
        )
        .reindex(range(1, 13))
        .fillna({"avg_speed_hub_ms": 0.0, "avg_power_mw": 0.0, "energy_mwh": 0.0, "days": 0})
        .reset_index()
    )

    return {
        "location": str(subset.get("location", pd.Series(["Unknown"])).iloc[0]) if "location" in subset else "",
        "turbine_name": turbine_name,
        "n_turbines": n_turbines,
        "installed_capacity_mw": installed_capacity_mw,
        "measurement_height_m": height_to_metres(measurement_height),
        "hub_height_m": spec["hub_height_m"],
        "alpha": float(alpha),
        "use_density": bool(use_density),
        "loss_factor": loss_factor,
        "valid_days": valid_days,
        "start_date": subset["date"].min(),
        "end_date": subset["date"].max(),
        "avg_measured_speed_ms": float(np.mean(measured_speed)),
        "avg_hub_speed_ms": float(np.mean(hub_speed)),
        "avg_power_mw": avg_power_mw,
        "max_power_mw": max_power_mw,
        "annual_energy_mwh": annual_energy_mwh,
        "capacity_factor_pct": float(capacity_factor_pct),
        "equivalent_full_load_hours": float(equivalent_full_load_hours),
        "loss_adjusted_energy_mwh": float(annual_energy_mwh),
        "daily": daily,
        "monthly": monthly,
    }
