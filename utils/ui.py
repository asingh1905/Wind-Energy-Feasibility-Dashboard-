"""Shared UI helpers and visual theme for the Wind Energy Feasibility Dashboard."""
from __future__ import annotations

import html
from typing import Any, Iterable, Optional

import numpy as np
import plotly.graph_objects as go
import streamlit as st

REPO_URL = "https://github.com/asingh1905/Wind-Energy-Feasibility-Dashboard-"
ISSUES_URL = f"{REPO_URL}/issues"

PALETTE = {
    "teal": "#2dd4bf",
    "sky": "#38bdf8",
    "blue": "#60a5fa",
    "amber": "#f59e0b",
    "green": "#34d399",
    "rose": "#fb7185",
    "violet": "#a78bfa",
    "slate": "#94a3b8",
    "grid": "rgba(148, 163, 184, 0.16)",
    "axis": "rgba(148, 163, 184, 0.35)",
    "bg_card": "rgba(17, 24, 39, 0.72)",
    "border": "rgba(148, 163, 184, 0.18)",
}

SERIES_COLORS = [
    PALETTE["teal"], PALETTE["sky"], PALETTE["amber"], PALETTE["rose"],
    PALETTE["violet"], PALETTE["green"], PALETTE["blue"], "#f97316",
    "#e879f9", "#22d3ee", "#facc15", "#84cc16",
]

RESOURCE_ORDER = ["Poor", "Marginal", "Fair", "Good", "Excellent", "Outstanding"]
RESOURCE_COLORS = {
    "Poor": PALETTE["rose"],
    "Marginal": PALETTE["amber"],
    "Fair": "#facc15",
    "Good": PALETTE["green"],
    "Excellent": PALETTE["sky"],
    "Outstanding": PALETTE["violet"],
}

SEASON_ORDER = ["Winter", "Spring", "Summer", "Autumn"]
MONTH_ORDER = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]


def configure_page(title: str, page_icon: str = "🌬️", subtitle: str | None = None) -> None:
    """Set Streamlit page configuration and inject the shared visual theme."""
    st.set_page_config(
        page_title=f"{title} | Wind Energy Feasibility",
        page_icon=page_icon,
        layout="wide",
        initial_sidebar_state="auto",
        menu_items={
            "Get Help": f"{REPO_URL}#readme",
            "Report a bug": ISSUES_URL,
            "About": (
                "Wind Energy Feasibility Dashboard — interactive exploration of "
                "NASA POWER daily wind data across Indian locations. Built with "
                "Streamlit, Plotly, and pandas."
            ),
        },
    )
    inject_css()


def inject_css() -> None:
    st.markdown(
        """
        <style>
        :root {
            --wind-card: rgba(17, 24, 39, 0.72);
            --wind-border: rgba(148, 163, 184, 0.18);
            --wind-teal: #2dd4bf;
            --wind-sky: #38bdf8;
            --wind-amber: #f59e0b;
            --wind-muted: #94a3b8;
        }
        .stApp {
            background:
                radial-gradient(1100px 560px at 8% -10%, rgba(45, 212, 191, 0.14), transparent 60%),
                radial-gradient(900px 500px at 95% 0%, rgba(56, 189, 248, 0.12), transparent 55%),
                #0b1120;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0f172a 0%, #0b1120 100%);
            border-right: 1px solid var(--wind-border);
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1400px;
        }
        h1, h2, h3 { letter-spacing: -0.02em; }
        .wind-hero {
            position: relative;
            overflow: hidden;
            padding: 1.55rem 1.75rem;
            margin-bottom: 1.1rem;
            border-radius: 18px;
            border: 1px solid var(--wind-border);
            background:
                linear-gradient(120deg, rgba(45, 212, 191, 0.15), rgba(56, 189, 248, 0.08) 52%, rgba(15, 23, 42, 0.25));
            box-shadow: 0 18px 45px -30px rgba(0, 0, 0, 0.8);
        }
        .wind-eyebrow {
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: var(--wind-teal);
            margin-bottom: 0.45rem;
        }
        .wind-hero h1 {
            font-size: clamp(1.7rem, 3vw, 2.45rem);
            line-height: 1.12;
            margin: 0 0 0.5rem 0;
            color: #f8fafc;
        }
        .wind-hero p {
            margin: 0;
            color: #cbd5e1;
            font-size: 0.98rem;
            max-width: 900px;
            line-height: 1.55;
        }
        [data-testid="stMetric"] {
            background: var(--wind-card);
            border: 1px solid var(--wind-border);
            border-radius: 14px;
            padding: 0.8rem 1rem;
            box-shadow: 0 14px 34px -28px rgba(0, 0, 0, 0.9);
        }
        [data-testid="stMetricLabel"] {
            color: var(--wind-muted) !important;
            font-size: 0.78rem !important;
            font-weight: 600 !important;
            letter-spacing: 0.02em;
        }
        [data-testid="stMetricValue"] {
            color: #f8fafc;
            font-weight: 700;
            font-size: 1.7rem;
            line-height: 1.25;
        }
        .wind-caption {
            color: var(--wind-muted);
            font-size: 0.8rem;
            line-height: 1.45;
            margin-top: -0.25rem;
            margin-bottom: 0.75rem;
        }
        .wind-section-title {
            display: flex;
            align-items: center;
            gap: 0.55rem;
            margin: 0.6rem 0 0.35rem 0;
            font-size: 1.15rem;
            font-weight: 700;
            color: #f1f5f9;
        }
        .wind-note {
            background: rgba(56, 189, 248, 0.08);
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-left: 4px solid var(--wind-sky);
            border-radius: 12px;
            padding: 0.85rem 1rem;
            color: #cbd5e1;
            font-size: 0.86rem;
            line-height: 1.55;
            margin: 0.6rem 0;
        }
        .wind-warning {
            background: rgba(245, 158, 11, 0.08);
            border: 1px solid rgba(245, 158, 11, 0.28);
            border-left: 4px solid var(--wind-amber);
            border-radius: 12px;
            padding: 0.85rem 1rem;
            color: #fde68a;
            font-size: 0.86rem;
            line-height: 1.55;
            margin: 0.6rem 0;
        }
        .wind-footer {
            margin-top: 2rem;
            padding: 1.1rem 1.2rem;
            border-radius: 14px;
            border: 1px solid var(--wind-border);
            background: rgba(15, 23, 42, 0.55);
            color: var(--wind-muted);
            font-size: 0.8rem;
            line-height: 1.55;
            text-align: center;
        }
        .wind-footer strong { color: #e2e8f0; }
        .wind-footer a { color: var(--wind-teal); text-decoration: none; }
        .stTabs [data-baseweb="tab-list"] { gap: 0.35rem; }
        .stTabs [data-baseweb="tab"] {
            border-radius: 10px;
            padding: 0.45rem 0.85rem;
            background: rgba(15, 23, 42, 0.55);
            border: 1px solid var(--wind-border);
        }
        .stTabs [aria-selected="true"] {
            background: rgba(45, 212, 191, 0.14) !important;
            border-color: rgba(45, 212, 191, 0.45) !important;
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #0d9488, #0891b2);
            border: 1px solid rgba(45, 212, 191, 0.45);
            color: #f8fafc;
            font-weight: 600;
        }
        .stDownloadButton > button {
            border: 1px solid var(--wind-border);
            background: rgba(15, 23, 42, 0.6);
        }
        div[data-testid="stExpander"] {
            border: 1px solid var(--wind-border);
            border-radius: 12px;
            background: rgba(15, 23, 42, 0.35);
        }
        @media (max-width: 720px) {
            .block-container { padding: 3.75rem 0.85rem 2rem; max-width: 100%; }
            .wind-hero { padding: 1.1rem 1.1rem; border-radius: 14px; }
            .wind-hero h1 { font-size: 1.55rem; }
            .wind-hero p { font-size: 0.88rem; }
            .wind-section-title { font-size: 1.02rem; margin-top: 0.85rem; }
            [data-testid="stMetric"] { padding: 0.65rem 0.8rem; }
            [data-testid="stMetricValue"] { font-size: 1.35rem; }
            [data-testid="stMetricLabel"] { font-size: 0.7rem !important; white-space: normal; overflow: visible; }
            .wind-footer { padding: 0.9rem; font-size: 0.74rem; }
            .stTabs [data-baseweb="tab-list"] { overflow-x: auto; gap: 0.25rem; }
            .stTabs [data-baseweb="tab"] { padding: 0.4rem 0.65rem; font-size: 0.82rem; white-space: nowrap; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def hero(title: str, subtitle: str, eyebrow: str = "NASA POWER · Daily wind resource data") -> None:
    st.markdown(
        f"""
        <div class="wind-hero">
            <div class="wind-eyebrow">{html.escape(eyebrow)}</div>
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_title(title: str) -> None:
    st.markdown(f'<h3 class="wind-section-title">{html.escape(title)}</h3>', unsafe_allow_html=True)


def caption(text: str) -> None:
    st.markdown(f'<div class="wind-caption">{html.escape(text)}</div>', unsafe_allow_html=True)


def note(text: str, warning: bool = False) -> None:
    cls = "wind-warning" if warning else "wind-note"
    st.markdown(f'<div class="{cls}">{html.escape(text)}</div>', unsafe_allow_html=True)


def metric_cards(items: Iterable[dict[str, Any]], columns: Optional[int] = None) -> None:
    """Render native, accessible Streamlit metric cards in a row."""
    items = list(items)
    if not items:
        return
    cols = st.columns(columns or len(items))
    for col, item in zip(cols, items):
        with col:
            st.metric(
                label=str(item.get("label", "")),
                value=item.get("value", "—"),
                delta=item.get("delta"),
                help=item.get("help"),
                border=bool(item.get("border", True)),
            )


def sequential_colors(
    values: Iterable[float],
    low: tuple[int, int, int] = (15, 118, 110),
    mid: tuple[int, int, int] = (45, 212, 191),
    high: tuple[int, int, int] = (250, 204, 21),
) -> list[str]:
    """Map numeric values to a teal-to-amber RGB list for bar chart markers."""
    arr = np.asarray(list(values), dtype=float)
    finite = np.isfinite(arr)
    if not finite.any():
        return [f"rgb{mid}" for _ in arr]
    lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
    norm = np.full(len(arr), 0.5) if hi <= lo else (arr - lo) / (hi - lo)
    norm = np.nan_to_num(norm, nan=0.5)

    def _mix(left: tuple[int, int, int], right: tuple[int, int, int], t: float) -> str:
        r = round(left[0] + (right[0] - left[0]) * t)
        g = round(left[1] + (right[1] - left[1]) * t)
        b = round(left[2] + (right[2] - left[2]) * t)
        return f"rgb({r},{g},{b})"

    colors = []
    for t in norm:
        if t <= 0.5:
            colors.append(_mix(low, mid, float(t) * 2))
        else:
            colors.append(_mix(mid, high, (float(t) - 0.5) * 2))
    return colors


def style_figure(
    fig: go.Figure,
    height: int = 420,
    legend: bool = True,
    hovermode: str = "x unified",
    show_title: bool = False,
) -> go.Figure:
    """Apply the shared dark Plotly styling to a figure."""
    if not show_title:
        fig.update_layout(title=None)
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e5e7eb", family="system-ui, -apple-system, Segoe UI, sans-serif", size=13),
        colorway=SERIES_COLORS,
        hovermode=hovermode if hovermode in ("x unified", "closest", "x", "y") else "x unified",
        hoverlabel=dict(bgcolor="#0f172a", bordercolor=PALETTE["border"], font=dict(color="#e5e7eb")),
        showlegend=legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11.5),
            traceorder="normal",
        )
        if legend
        else dict(),
        margin=dict(l=18, r=18, t=52 if legend else 28, b=18),
    )
    fig.update_xaxes(
        gridcolor=PALETTE["grid"], linecolor=PALETTE["axis"], zeroline=False,
        automargin=True, title_standoff=10,
    )
    fig.update_yaxes(
        gridcolor=PALETTE["grid"], linecolor=PALETTE["axis"], zeroline=False,
        automargin=True, title_standoff=8,
    )
    return fig


def plotly_chart(fig: go.Figure, key: str) -> None:
    """Render a styled Plotly figure with a unique key and clean modebar."""
    height = int(fig.layout.height) if fig.layout.height else 420
    st.plotly_chart(
        fig,
        width="stretch",
        height=height,
        theme=None,
        key=key,
        config={"displaylogo": False, "responsive": True, "displayModeBar": False, "scrollZoom": False},
    )


def render_footer(source_note: str = "NASA POWER daily data · Built with Streamlit & Plotly") -> None:
    st.markdown(
        f"""
        <div class="wind-footer">
            <strong>Wind Energy Feasibility Dashboard</strong><br>
            {html.escape(source_note)}<br>
            <a href="{REPO_URL}" target="_blank" rel="noopener">GitHub repository</a>
        </div>
        """,
        unsafe_allow_html=True,
    )


def load_data_or_stop():
    """Load the shared dataset, showing a helpful error instead of a traceback."""
    from utils.data_loader import load_wind_data

    try:
        return load_wind_data()
    except Exception as exc:  # pragma: no cover - UI guard
        st.error(f"Could not load the wind dataset: {exc}")
        st.stop()
