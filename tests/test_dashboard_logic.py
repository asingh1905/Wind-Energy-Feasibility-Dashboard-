from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils import energy
from utils.data_loader import (
    classify_wind_resource_array,
    export_dataframe,
    get_data_quality,
    load_wind_data,
)
from utils.forecasting import fit_sarima_forecast


def test_classification_thresholds():
    speeds = np.array([2.0, 4.5, 5.5, 6.5, 7.5])
    wpd = np.array([20.0, 80.0, 250.0, 350.0, 600.0])
    assert classify_wind_resource_array(speeds, wpd).tolist() == [
        "Poor", "Marginal", "Fair", "Good", "Excellent"
    ]


def test_power_curve_physics():
    speeds = np.array([0.0, 2.9, 3.0, 7.0, 12.5, 13.0, 24.9, 25.0, 30.0])
    power = energy.turbine_power_kw(speeds, "2.0 MW", air_density=1.225, use_density=True)
    assert power[0] == pytest.approx(0.0)
    assert power[1] == pytest.approx(0.0)
    # Cubic ramp between cut-in (3) and rated (12.5)
    expected_7 = 2000.0 * (7.0 ** 3 - 3.0 ** 3) / (12.5 ** 3 - 3.0 ** 3)
    assert power[3] == pytest.approx(expected_7, rel=1e-9)
    assert power[4] == pytest.approx(2000.0)
    assert power[5] == pytest.approx(2000.0)
    assert power[6] == pytest.approx(2000.0)
    assert power[7] == pytest.approx(0.0)
    assert power[8] == pytest.approx(0.0)


def test_density_correction_direction():
    at_standard = energy.turbine_power_kw(8.0, "2.0 MW", air_density=1.225, use_density=True)
    lower_rho = energy.turbine_power_kw(8.0, "2.0 MW", air_density=1.0, use_density=True)
    higher_rho = energy.turbine_power_kw(8.0, "2.0 MW", air_density=1.3, use_density=True)
    assert lower_rho < at_standard < higher_rho
    assert energy.turbine_power_kw(8.0, "2.0 MW", air_density=1.0, use_density=False) == pytest.approx(at_standard)


def test_height_extrapolation():
    result = energy.extrapolate_wind_speed(6.0, "10m", "50m", alpha=0.14)
    assert float(result) == pytest.approx(6.0 * 5.0 ** 0.14, rel=1e-9)
    with pytest.raises(ValueError):
        energy.extrapolate_wind_speed(6.0, "10m", "50m", alpha=0.9)


def test_farm_energy_and_losses():
    dates = pd.date_range("2023-01-01", periods=365, freq="D")
    df = pd.DataFrame(
        {
            "date": dates,
            "location": "Test City",
            "wind_speed_50m": 12.5,
            "air_density": 1.225,
        }
    )
    result = energy.estimate_city_production(
        df,
        wind_column="wind_speed_50m",
        turbine_name="2.0 MW",
        n_turbines=10,
        measurement_height="50m",
        terrain="Open flat terrain",
        use_density=True,
    )
    assert result is not None
    assert result["location"] == "Test City"
    assert result["valid_days"] == 365
    assert result["installed_capacity_mw"] == pytest.approx(20.0)
    assert result["capacity_factor_pct"] == pytest.approx(100.0, rel=1e-6)
    assert result["annual_energy_mwh"] == pytest.approx(20.0 * 8760.0, rel=1e-6)
    assert result["equivalent_full_load_hours"] == pytest.approx(8760.0, rel=1e-6)
    assert int(result["monthly"]["days"].sum()) == 365

    derated = energy.estimate_city_production(
        df,
        wind_column="wind_speed_50m",
        turbine_name="2.0 MW",
        n_turbines=10,
        measurement_height="50m",
        availability_pct=90.0,
        wake_loss_pct=10.0,
        other_loss_pct=0.0,
    )
    assert derated["capacity_factor_pct"] == pytest.approx(81.0, rel=1e-6)

    below_cutin = energy.estimate_city_production(
        df.assign(wind_speed_50m=2.0),
        wind_column="wind_speed_50m",
        turbine_name="2.0 MW",
        measurement_height="50m",
    )
    assert below_cutin["capacity_factor_pct"] == pytest.approx(0.0)
    assert below_cutin["annual_energy_mwh"] == pytest.approx(0.0)


def test_loader_validation_quality_and_exports(tmp_path):
    rows = []
    for i in range(1, 13):
        rows.append(
            {
                "date": f"{i:02d}-01-2024",
                "location": "Test Town",
                "wind_speed_2m": 2.0 + i * 0.1,
                "wind_speed_10m": 3.0 + i * 0.1,
                "wind_speed_50m": 4.0 + i * 0.1,
                "air_density": 1.2,
                "temperature_2m": 25.0,
                "surface_pressure": 100.0,
            }
        )
    # Add a duplicate location-date and one invalid date to ensure they are cleaned.
    rows.append(dict(rows[0]))
    rows.append({**rows[1], "date": "not-a-date"})
    csv_path = tmp_path / "sample.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    df = load_wind_data(file_path=str(csv_path))
    assert len(df) == 12
    assert df["location"].nunique() == 1
    assert df["month"].iloc[0] == 1
    assert df["season"].iloc[0] == "Winter"
    assert "wind_power_density_10m" in df.columns
    assert "wind_resource_class_10m" in df.columns
    assert "turbine_operational_10m" in df.columns

    quality = get_data_quality(df)
    assert quality["rows"] == 12
    assert quality["duplicates"] == 0
    assert quality["missing_pct"] == pytest.approx(0.0)

    for fmt in ("CSV", "JSON", "Excel"):
        payload, mime, ext = export_dataframe(df, fmt)
        assert isinstance(payload, bytes) and len(payload) > 0
        assert ext in {"csv", "json", "xlsx"}
    excel_payload, _, _ = export_dataframe(df, "Excel")
    parsed = pd.read_excel(io.BytesIO(excel_payload))
    assert len(parsed) == 12


def test_sarima_forecast_is_real_and_ordered():
    idx = pd.date_range("2018-01-31", periods=72, freq="ME")
    t = np.arange(len(idx))
    values = 5.0 + 1.2 * np.sin(2.0 * np.pi * t / 12.0) + 0.01 * t
    series = pd.Series(values, index=idx, name="wind_speed_10m")
    result = fit_sarima_forecast(series, "Test Town", "wind_speed_10m", horizon_months=4)
    forecast = result["forecast"]
    assert len(forecast) == 4
    assert result["n_observations"] == 72
    assert np.isfinite(result["aic"])
    assert (forecast["lower_95"] <= forecast["forecast"] + 1e-9).all()
    assert (forecast["forecast"] <= forecast["upper_95"] + 1e-9).all()
    assert (forecast["forecast"] >= 0).all()
    assert result["metrics"]["mae"] is not None
    assert result["metrics"]["rmse"] is not None
    assert result["metrics"]["holdout_months"] == 12

    short = pd.Series(values[:20], index=idx[:20])
    with pytest.raises(ValueError):
        fit_sarima_forecast(short, "Short", "wind_speed_10m", horizon_months=3)
