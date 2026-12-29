# Wind Energy Feasibility Dashboard

> **Concept:** An interactive Streamlit dashboard for screening wind-energy resources and fitting SARIMA monthly forecasts across 127 Indian locations using 2014–2025 NASA POWER daily data.

An interactive Streamlit dashboard for exploring wind resources at Indian locations, estimating screening-level wind-farm energy output, and fitting monthly wind forecasts. It uses NASA POWER daily data for 127 locations from January 2014 to August 2025.

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Live app:** https://windenergy.streamlit.app/

> Deployed on Streamlit Community Cloud from this repository. If the app is configured as private on Streamlit Cloud, sign in with the account that owns it; for a public portfolio link, set app visibility to public in the Streamlit Cloud dashboard.

![Overview](docs/screenshots/overview.png)

![SARIMA forecast](docs/screenshots/sarima-forecast.png)

> This is a screening and learning tool built from daily mean NASA POWER data. It is not a bankable wind resource assessment or a manufacturer-specific yield study.

## What is in the dashboard

| Page | What it does |
| --- | --- |
| **Overview** (`Dashboard.py`) | Shows real dataset coverage and quality metrics, top locations by mean wind speed, resource-class mix, seasonal heatmap and monthly pattern. |
| **Wind Analytics** (`pages/01_Wind_Analytics.py`) | Filters by location(s), year, season, measurement height and speed statistic. Includes time series, histograms, box plots, seasonal comparisons, a wind rose, turbine operating-status shares, summary statistics and CSV/Excel/JSON export. |
| **Energy Production** (`pages/02_Energy_Production.py`) | Estimates screening-level farm output with an explicit turbine model, hub-height wind extrapolation, optional air-density correction, optional availability/wake/other losses, monthly profiles, power curves and CSV summary/monthly export. |
| **SARIMA Forecasting** (`pages/03_SARIMA_Forecasting.py`) | Fits a genuine seasonal ARIMA (`SARIMAX`) model on a location's monthly series, evaluates it on a 12-month holdout, and shows forecasts with 95% prediction intervals, AIC/BIC and export. Results are cached per session. |

## Dataset

- **Source:** NASA POWER daily point data, processed for Indian locations (wind speed and direction at 2 m, 10 m, 50 m; temperature, pressure, humidity, precipitation; derived air density and power density).
- **File:** `data/selected_cities/selected_cities_310825.csv` (path can be overridden with `WIND_DATA_PATH`).
- **Coverage in this copy:** 127 locations, 521,057 daily location-date records, 2014-01-01 to 2025-08-31.
- **Data quality:** no missing cells in the core processed columns and no duplicate location-date rows; per-location history lengths vary from 243 to 4,261 days, and some locations have shorter records.
- **Derived fields:** wind power density `WPD = 0.5 × ρ × v³`; air density from pressure and temperature where needed; resource classes and turbine operating status described below.

## Correctness and rebuild notes

This version corrects several issues in the earlier dashboard implementation:

- Replaced the incorrect concentrated-power `(v - v_cutin) / (v_rated - v_cutin)³` turbine curve with the proper cubic ramp `(v³ - v_cutin³) / (v_rated³ - v_cutin³)` between cut-in and rated speed, capped at rated power and zero outside cut-in/cut-out.
- Removed the 100 m height option (the dataset only has 2 m, 10 m and 50 m measurements) and no longer labels the energy calculation as an “IEC 61400-12-1” power-curve method; the power law and simplified curve are now labelled as transparent screening approximations.
- Replaced the random-number `SARIMA` demo forecasts with genuine `statsmodels` SARIMAX fits on monthly data, real AIC/BIC and last-12-month holdout MAE/RMSE/MAPE. Forecast state is tied to the requested location, variable and horizon, and a visible warning appears if sidebar settings change without re-running.
- Removed hardcoded “data quality” percentages; all completeness, duplicate, coverage and location metrics are calculated from the loaded file.
- Fixed resource-class legends to match the dataset's actual speed + power-density thresholds (including the absence of an “Outstanding” class in this dataset).
- Fixed global `df` reuse and stale per-page loading; all pages now share one validated, cached loader and filter their own copies.
- Fixed the daily-vs-hourly mismatch in the energy page and added explicit units, date ranges, days analysed and assumptions.
- Added `openpyxl` for Excel export, updated dependency bounds for current Python/pandas/Streamlit, and fixed the Streamlit entry point to `Dashboard.py`.
- Improved UI/UX with a consistent dark theme, shared styling, accessible metric cards, clear caveats, working downloads and tested calculations. See [docs/UI_UX_AUDIT.md](docs/UI_UX_AUDIT.md) for the full desktop/mobile browser QA checklist of layout, chart, table, copy and performance fixes.
- Reduced loader memory from ~515 MB process RSS to ~310 MB (dataframe ~142 MB → ~49 MB) and first-load time from ~6.9 s to ~2.2 s using `float32`, categorical dimensions and unused-column cleanup — important for Streamlit Community Cloud's memory limits.

## Run locally

```bash
git clone https://github.com/asingh1905/Wind-Energy-Feasibility-Dashboard-.git
cd Wind-Energy-Feasibility-Dashboard-
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run Dashboard.py
```

If the dataset lives outside the repository, point to it with:

```bash
WIND_DATA_PATH=/path/to/selected_cities_310825.csv streamlit run Dashboard.py
```

Optional development dependencies and tests:

```bash
pip install -r requirements-dev.txt
pytest -q
```

The first dataset load takes a few seconds while the CSV is validated and typed; Streamlit caches the loaded dataframe. SARIMA fitting is done on demand (typically a few seconds per selection) and cached for the session.

## Project structure

```text
Wind-Energy-Feasibility-Dashboard-/
├── Dashboard.py                      # Overview page / Streamlit entry point
├── pages/
│   ├── 01_Wind_Analytics.py
│   ├── 02_Energy_Production.py
│   └── 03_SARIMA_Forecasting.py
├── utils/
│   ├── data_loader.py                # validated cached loading, filtering, quality, export
│   ├── energy.py                     # power curve, height/density correction, farm energy
│   ├── forecasting.py                # real SARIMA fit, holdout metrics, caching
│   └── ui.py                         # shared theme, CSS, Plotly styling, UI helpers
├── tests/
│   └── test_dashboard_logic.py       # data, physics, export and SARIMA tests
├── data/selected_cities/             # processed NASA POWER dataset
├── models/                           # legacy batch-training artifacts (not used by live forecasts)
├── wind_details_extract_NASA_POWER.py  # data collection/processing script (aiohttp)
├── sarima_training_script_.py        # legacy batch-training experiment
├── .streamlit/config.toml
├── requirements.txt
├── requirements-dev.txt
├── LICENSE                           # MIT
└── README.md
```

## Methodology and definitions

### Wind power density

`WPD = 0.5 × ρ × v³` in W/m², where `ρ` is air density (kg/m³) and `v` is wind speed (m/s). The dataset's `wind_power_density_10m` and `wind_power_density_50m` columns match this equation.

### Resource classes (daily records)

| Class | Wind speed | Power density |
| --- | --- | --- |
| Excellent | ≥ 7.0 m/s | and ≥ 500 W/m² |
| Good | ≥ 6.0 m/s | and ≥ 300 W/m² |
| Fair | ≥ 5.0 m/s | and ≥ 200 W/m² |
| Marginal | ≥ 4.0 m/s | — |
| Poor | < 4.0 m/s | — |

The dataset contains no “Outstanding” daily records; that label is reserved for extended data and is not shown as a fabricated category.

### Turbine operating status

`Operating`: 3–25 m/s; `Below cut-in`: v < 3 m/s; `Above cut-out`: v > 25 m/s. The current dataset contains Operating and Below cut-in days.

### Energy estimates

- Measured wind speed at the selected height is extrapolated to turbine hub height with the empirical power law `v_hub = v_meas × (z_hub / z_meas)^α`. The Hellmann exponent `α` is selectable from illustrative terrain presets.
- Optional air-density correction uses `v_eff = v_hub × (ρ / 1.225)^(1/3)` with the daily `air_density` column.
- The illustrative turbine power curve is zero below cut-in and at/above cut-out; between cut-in and rated speed it uses `P = P_rated × (v_eff³ - v_cutin³) / (v_rated³ - v_cutin³)`; above rated speed it is capped at rated power.
- Farm power = turbine power × turbine count × combined loss factor (availability × (1 - wake loss) × (1 - other losses)). Daily mean power × 24 h gives daily energy; annualised energy = mean daily power × 8760 h.
- Capacity factor = mean power / installed capacity; full-load hours = annualised energy / installed capacity.

These are screening estimates: they exclude site measurements, terrain speed-up, detailed wake modelling, turbulence, icing, curtailment, grid availability and manufacturer-specific curves.

### SARIMA forecasting

- Daily values for a location and target variable are aggregated to monthly means; a shortest history of 36 months is required.
- A small candidate list of `SARIMAX` specifications with constant trend is fitted with `statsmodels`; a converged specification is preferred, with the lowest-AIC finite fit as an honest fallback. AIC, BIC, order and convergence status are shown.
- The last 12 months are held out to compute MAE, RMSE and MAPE before refitting on the full series; forecast intervals are the model's 95% prediction intervals for monthly means.
- Forecasts are statistical projections of monthly averages, not daily/hourly forecasts or bankable energy assessments. High holdout error warnings are shown when MAPE exceeds 20%.

## Scope and limitations

NASA POWER data are modelled/reanalysis point values, not measurements at a proposed turbine site. Location histories vary in length and are daily means. The dashboard is intended for exploration, comparison, teaching and initial screening. Bankable wind assessments require on-site mast/LiDAR measurements, long-term correlation, terrain and wake modelling, electrical losses, grid constraints, environmental constraints and manufacturer power curves.

The legacy files in `models/` and `sarima_training_script_.py` are earlier batch experiments kept for reference; the live SARIMA page fits models directly from the current data.

## Author

**Anshuman Singh** · [GitHub](https://github.com/asingh1905) · [LinkedIn](https://www.linkedin.com/in/asingh1905/)

Licensed under the [MIT License](LICENSE).
