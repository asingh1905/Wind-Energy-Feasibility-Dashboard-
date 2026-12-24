# UI/UX audit — Wind Energy Feasibility Dashboard

This pass combined code inspection, Streamlit AppTest runs, and real browser screenshots at desktop
(1440×1000) and mobile (390×844) widths. All issues below were fixed and re-checked.

## Fixed issues

### Layout and responsive behaviour
- Mobile sidebar started **expanded**, covering most of the 390px viewport → switched page config to
  `initial_sidebar_state="auto"`; sidebar now starts collapsed and opens on demand.
- Mobile hero was rendered **under the fixed top bar** → added mobile top padding so the hero clears the
  60px header; verified hero top = 76px.
- KPI cards truncated labels/values in 4–5 column rows → shortened labels, reduced metric font size,
  compacted coverage value, and added mobile-specific typography/stacking rules.
- Equal-height "Continue exploring" cards and consistent section headings (semantic `h3`).
- Tabs styled with overflow scrolling on small screens; tab names shortened where needed.

### Charts (Plotly)
- Plotly modebars were permanently visible on every chart (clutter) → hidden by default; hover remains
  available. Reserved chart heights passed to `st.plotly_chart` to avoid layout shift/blank placeholders.
- Clipped horizontal bar y-labels → enabled `automargin` on all axes globally.
- X-axis titles collided with tick labels (ranking and monthly charts) → auto-margins, title standoff,
  larger bottom margins, and 2-month tick labels on the overview monthly chart.
- Secondary y-axes on monthly charts had crowded/over-specific tick values → limited ticks and set
  decimal formatting; axis titles given explicit standoff.
- Overview heatmap showed **full float32 values** (`7.329999923...`) and `NaN` labels → formatted cell text
  as two decimals, `—` for missing cells, and increased text contrast with a darker teal scale.
- Overview donut had overlapping percent labels on small slices → removed in-slice labels; legend now
  shows `Class — xx.x%`; center total retained; hover cleaned.
- Wind-rose compass labels (`WNW`, `ENE`, etc.) were clipped at the SVG edge → expanded left/right
  margins, smaller angular/radial tick fonts.
- Histogram mean/median annotations overlapped → combined into a single badge at top-right; lines remain.
- Energy monthly chart right-axis tick values changed from 3 decimals to 2-decimal formatting.
- Energy scatter heading wrapped awkwardly → shortened ("Speed vs power · location").
- SARIMA forecast legend order was reversed/unclear and CI swatch invisible → explicit trace order,
  shorter labels (`Historical mean`, `95% CI`, `SARIMA forecast`), and an amber dotted CI boundary.
- SARIMA/time-series date ticks normalized with `%b %Y` formatting; empty/initial history preview clean.

### Tables and data UX
- Summary tables showed **extra blank rows** due to fixed heights → removed fixed heights for small
  summary tables; scrollable preview tables keep fixed 380px height.
- Analytics data preview showed 22 columns and raw float headers → default compact, human-readable
  columns with units, decimal formats, and short headers; optional "Show all dataset columns" checkbox;
  full export still includes every column.
- Analytics/Energy summary tables use compact column widths/headers; no redundant duplicate columns.
- Preview dates formatted `YYYY-MM-DD`; monthly Energy table casts `Days` to integers.
- Export panel on Analytics wrapped in a bordered card with aligned controls and full-width button;
  Energy export simplified to two side-by-side buttons plus caption.
- SARIMA forecast table/download full-width; empty-state KPIs reduced from 5 to 4 cards.

### Copy, definitions and data accuracy
- Backticks inside HTML-escaped caption/note components displayed literally → removed from rendered
  captions/help text (kept valid Markdown inside expanders).
- Fixed Energy grammar (`turbine(s)`, `location(s)` → correct singular/plural).
- Shortened the truncated period dropdown option to `All years (annual average)`.
- Partial-year warning now appears for **every** short-coverage location (not only single-location mode).
- Removed duplicated methodology wording in Energy ("2.0 MW (2.0 MW, ...)").
- Resource-class captions explain that classes are defined for 10 m/50 m and which column is shown for 2 m.
- All rendered data values remain computed from the dataset; no fabricated quality percentages.

### Performance and reliability
- Dataset loader optimized for Streamlit Community Cloud:
  - `float32` continuous columns, categorical dimensions, removal of unused derived columns
    (`day`, `month_name`).
  - Dataframe size reduced from ~142 MB to ~49 MB; process RSS from ~515 MB to ~310 MB;
    load time ~6.9 s → ~2.2 s on the host.
  - Added cache spinner message for first load.
- Fixed `st.set_page_config` menu URL validation error caught by AppTest.
- Fixed invalid Plotly trace property (`insidetextorientation`) and a missing `class_col` variable in
  Analytics preview; both caught by AppTest before deployment.
- Verified via:
  - `pytest -q tests/test_dashboard_logic.py` — 7 passed.
  - Streamlit AppTest on all four pages, plus interactive checks for multi-location Analytics, 2 m
    selection, multi-location Energy, and a real SARIMA button click (converged model, zero exceptions).
  - Live browser checks: zero page errors/console warnings; desktop/mobile screenshots reviewed.

## Remaining notes
- The canonical public URL is `https://windenergy.streamlit.app/`. When checked unauthenticated on
  2026-12-24, Streamlit Cloud redirected to its sign-in flow, so the Cloud app's visibility must be set to
  public in the Streamlit Cloud dashboard for recruiters/visitors to open it without an account.
- The legacy `models/` pickles and `sarima_training_script_.py` remain archived reference artifacts; the
  live SARIMA page fits models on demand from the current dataset and does not read those pickles.
