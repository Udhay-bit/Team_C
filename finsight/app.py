import html
import os
import re
from typing import Dict, List, Optional, Tuple

# Force a consistent light theme before Streamlit initializes.
os.environ["STREAMLIT_THEME_BASE"] = "light"
os.environ["STREAMLIT_THEME_PRIMARY_COLOR"] = "#0f766e"
os.environ["STREAMLIT_THEME_TEXT_COLOR"] = "#34433f"
os.environ["STREAMLIT_THEME_BACKGROUND_COLOR"] = "#f4f6f5"
os.environ["STREAMLIT_THEME_SECONDARY_BACKGROUND_COLOR"] = "#ffffff"

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.analyzer import (
    analyze_monthly_trends,
    analyze_product_performance,
    analyze_yearly_trends,
)
from src.data_processor import load_uploaded_file, validate_and_clean_data
from src.database import load_records, save_records
from src.forecaster import train_and_forecast
from src.sample_data import generate_sample_data as generate_src_sample_data

# ---------------------------------------------------------------------------
# Page configuration & design tokens
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="FinSight | Revenue & Demand Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _st_version() -> Tuple[int, int]:
    m = re.match(r"(\d+)\.(\d+)", st.__version__)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


# Streamlit 1.50+ replaced use_container_width with width="stretch".
STRETCH = {"width": "stretch"} if _st_version() >= (1, 50) else {"use_container_width": True}
# "localized" number format (browser locale grouping) needs 1.43+.
NUM_FMT = "localized" if _st_version() >= (1, 43) else "%d"

P = {
    "accent": "#0f766e",
    "accent_ink": "#0b5a54",
    "ink": "#14201e",
    "text": "#34433f",
    "muted": "#66736f",
    "faint": "#9aa5a1",
    "line": "#e2e8e6",
    "line_strong": "#cdd6d3",
    "grid": "#edf1ef",
    "pos": "#15803d",
    "neg": "#b42318",
    "warn": "#b45309",
    "blue": "#2f5d9e",
}
CHART_COLORS = ["#0f766e", "#2f5d9e", "#b45309", "#8b4f7d", "#64748b"]
FONT = "IBM Plex Sans, -apple-system, Segoe UI, sans-serif"
PLOT_CONFIG = {"displayModeBar": False}
SAMPLE_LABEL = "Sample data"
FILTER_KEYS = ["f_products", "f_period", "f_dates"]
PERIODS = ["All time", "Last 12 months", "Last 6 months", "Last 3 months", "Custom range"]

NAV_LABELS = {
    "Home": "Home",
    "Overview": "Dashboard",
    "Financial performance": "Financials",
    "Product intelligence": "Products",
    "Sales trends": "Sales",
    "Forecast studio": "Forecast",
    "Reports": "Reports",
    "Data workspace": "Data",
}


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

        :root {
            --accent: #0f766e; --accent-ink: #0b5a54; --accent-soft: #e4f1ef;
            --ink: #14201e; --text: #34433f; --muted: #66736f; --faint: #9aa5a1;
            --bg: #f4f6f5; --surface: #ffffff; --line: #e2e8e6; --line-strong: #cdd6d3;
            --pos: #15803d; --neg: #b42318; --warn: #b45309; --warn-soft: #fdf3e3;
        }

        #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"],
        [data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none !important; }
        header[data-testid="stHeader"] { background: transparent; height: 0; }

        html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
            background: var(--bg); color: var(--text); color-scheme: light;
        }
        .stApp, .stApp p, .stApp label, .stApp button, .stApp input, .stApp textarea, .stApp li,
        .stApp h1, .stApp h2, .stApp h3, .stApp h4, [data-baseweb="tab"],
        [data-baseweb="select"] div, [data-baseweb="popover"] li {
            font-family: 'IBM Plex Sans', -apple-system, 'Segoe UI', sans-serif;
        }
        .block-container { max-width: 1360px; padding: 1.1rem 2rem 4rem; }
        @media (max-width: 640px) { .block-container { padding: 1rem 1rem 3rem; } }

        /* ---------- Top bar ---------- */
        .brand { display: flex; align-items: center; gap: 10px; }
        .brand-mark { width: 30px; height: 30px; border-radius: 7px; background: var(--accent);
                      display: flex; align-items: center; justify-content: center; }
        .brand-name { font-size: 16px; font-weight: 600; color: var(--ink); letter-spacing: -0.01em; }
        .status { display: flex; justify-content: flex-end; }
        .chip { display: inline-flex; align-items: center; gap: 8px; padding: 5px 12px;
                border: 1px solid var(--line); border-radius: 999px; background: #fff;
                font-size: 12.5px; color: var(--text); white-space: nowrap; }
        .chip .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--pos); }
        .chip.sample .dot { background: var(--warn); }
        .chip .sub { color: var(--muted); padding-left: 8px; border-left: 1px solid var(--line); }
        .topbar-rule { height: 1px; background: var(--line); margin: 0.65rem 0 1.5rem; }

        .st-key-nav [role="radiogroup"], .st-key-sales_gran [role="radiogroup"] { gap: 2px; flex-wrap: nowrap; overflow-x: auto; }
        .st-key-nav [data-testid="stRadioOption"], .st-key-sales_gran [data-testid="stRadioOption"] {
            padding: 7px 12px !important; border-radius: 6px; margin: 0 !important; cursor: pointer; transition: background .12s ease;
        }
        .st-key-nav [data-testid="stRadioOption"] > div > div:first-child,
        .st-key-sales_gran [data-testid="stRadioOption"] > div > div:first-child { display: none !important; }
        .st-key-nav [data-testid="stRadioOption"] p, .st-key-sales_gran [data-testid="stRadioOption"] p {
            font-size: 13.5px; font-weight: 500; color: var(--muted); white-space: nowrap;
        }
        .st-key-nav [data-testid="stRadioOption"]:hover, .st-key-sales_gran [data-testid="stRadioOption"]:hover { background: rgba(15, 118, 110, 0.07); }
        .st-key-nav [data-testid="stRadioOption"]:hover p, .st-key-sales_gran [data-testid="stRadioOption"]:hover p { color: var(--ink); }
        .st-key-nav [data-testid="stRadioOption"][data-selected="true"],
        .st-key-sales_gran [data-testid="stRadioOption"][data-selected="true"] { background: var(--accent-soft); }
        .st-key-nav [data-testid="stRadioOption"][data-selected="true"] p,
        .st-key-sales_gran [data-testid="stRadioOption"][data-selected="true"] p { color: var(--accent-ink); font-weight: 600; }
        .st-key-nav [data-testid="stRadioOption"]:has(input:focus-visible),
        .st-key-sales_gran [data-testid="stRadioOption"]:has(input:focus-visible) { outline: 2px solid var(--accent); outline-offset: 1px; }

        /* ---------- Page header ---------- */
        .ptitle { font-size: 26px; font-weight: 600; color: var(--ink); letter-spacing: -0.025em; line-height: 1.2; }
        .psub { font-size: 14.5px; color: var(--muted); margin: 6px 0 0; max-width: 68ch; line-height: 1.5; }
        .phead { margin-bottom: 1.25rem; }
        .scope { font-size: 12.5px; color: var(--muted); margin: 2px 0 14px; }
        .notice { background: var(--warn-soft); border: 1px solid #f0dcb8; color: #6b3f0a;
                  border-radius: 8px; padding: 10px 14px; font-size: 13.5px; margin-bottom: 14px; }

        /* ---------- KPI band ---------- */
        .kband { display: grid; grid-template-columns: repeat(var(--n), minmax(0, 1fr));
                 background: #fff; border: 1px solid var(--line); border-radius: 10px; overflow: hidden; }
        .kcell { padding: 16px 20px 14px; border-left: 1px solid var(--line); min-width: 0; }
        .kcell:first-child { border-left: 0; }
        .klabel { font-size: 13px; color: var(--muted); font-weight: 500; }
        .kvalue { font-size: 26px; font-weight: 600; color: var(--ink); letter-spacing: -0.02em;
                  margin-top: 6px; line-height: 1.15; font-variant-numeric: tabular-nums;
                  overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        .kfoot { display: flex; align-items: flex-end; justify-content: space-between; gap: 8px; margin-top: 10px; min-height: 30px; }
        .kmeta { display: flex; flex-direction: column; gap: 1px; min-width: 0; }
        .kdelta { font-size: 12.5px; font-weight: 600; font-variant-numeric: tabular-nums; }
        .kdelta.pos { color: var(--pos); } .kdelta.neg { color: var(--neg); } .kdelta.flat { color: var(--muted); }
        .knote { font-size: 12px; color: var(--muted); }
        @media (max-width: 900px) {
            .kband { grid-template-columns: repeat(2, minmax(0, 1fr)); }
            .kcell:nth-child(odd) { border-left: 0; }
            .kcell:nth-child(n+3) { border-top: 1px solid var(--line); }
        }

        /* ---------- Cards & chart headers ---------- */
        [class*="st-key-card_"] {
            background: #fff !important; border: 1px solid var(--line) !important;
            border-radius: 10px !important; box-shadow: none !important;
        }
        .ctitle { font-size: 15px; font-weight: 600; color: var(--ink); letter-spacing: -0.01em; }
        .csub { font-size: 12.5px; color: var(--muted); margin: 2px 0 6px; }

        ul.hl { list-style: none; margin: 8px 0 4px; padding: 0; }
        ul.hl li { position: relative; padding: 9px 0 9px 20px; font-size: 14px; line-height: 1.5;
                   color: var(--text); border-top: 1px solid var(--line); }
        ul.hl li:first-child { border-top: 0; }
        ul.hl li::before { content: ""; position: absolute; left: 2px; top: 16px; width: 8px; height: 8px;
                           border-radius: 50%; background: var(--faint); }
        ul.hl li.pos::before { background: var(--pos); } ul.hl li.neg::before { background: var(--neg); }
        ul.hl li.warn::before { background: var(--warn); }

        dl.facts { margin: 8px 0 0; }
        dl.facts div { display: flex; justify-content: space-between; gap: 16px; padding: 8px 0; border-top: 1px solid var(--line); font-size: 13.5px; }
        dl.facts div:first-child { border-top: 0; }
        dl.facts dt { color: var(--muted); } dl.facts dd { margin: 0; color: var(--ink); font-weight: 500; text-align: right; overflow-wrap: anywhere; }

        .stApp table.schema th, .stApp table.schema td { border: 0 !important; border-bottom: 1px solid var(--line) !important; background: transparent !important; }
        table.schema { width: 100%; border-collapse: collapse; font-size: 13px; margin: 6px 0 10px; }
        table.schema th { text-align: left; color: var(--muted); font-weight: 500; padding: 6px 8px 6px 0; border-bottom: 1px solid var(--line); }
        table.schema td { padding: 7px 8px 7px 0; border-bottom: 1px solid var(--line); color: var(--text); }
        table.schema td:first-child { color: var(--ink); font-weight: 600; }

        /* ---------- Widgets ---------- */
        [data-testid="stWidgetLabel"] p { font-size: 13px !important; font-weight: 500 !important; color: var(--text) !important; }
        [data-baseweb="select"] > div, [data-baseweb="input"] > div {
            background: #fff !important; border-color: var(--line-strong) !important;
            border-radius: 8px !important; min-height: 40px; color: var(--ink) !important;
        }
        [data-baseweb="select"] > div:focus-within, [data-baseweb="input"] > div:focus-within {
            border-color: var(--accent) !important; box-shadow: 0 0 0 1px var(--accent) !important;
        }
        [data-baseweb="tag"] { background: var(--accent-soft) !important; border-radius: 6px !important; }
        [data-baseweb="tag"] span, [data-baseweb="tag"] svg { color: var(--accent-ink) !important; fill: var(--accent-ink) !important; }
        [data-tag] { background: var(--accent-soft) !important; border-radius: 6px !important; }
        [data-tag], [data-tag] span, [data-tag] button { color: var(--accent-ink) !important; }
        [data-baseweb="popover"] [role="listbox"], [data-baseweb="popover"] [role="option"],
        [data-baseweb="popover"] [data-baseweb="calendar"] { background: #fff !important; color: var(--ink) !important; }

        .stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--line); }
        .stTabs [data-baseweb="tab"] { height: 40px; padding: 0 14px; font-size: 13.5px; font-weight: 500; color: var(--muted); }
        .stTabs [aria-selected="true"] { color: var(--accent) !important; font-weight: 600; }
        .stTabs [data-baseweb="tab-highlight"] { background: var(--accent) !important; }
        .stTabs [data-baseweb="tab-border"] { background: transparent !important; }

        button[kind="primary"] { background: var(--accent) !important; border: 1px solid var(--accent) !important;
                                 color: #fff !important; border-radius: 8px; font-weight: 500; }
        button[kind="primary"] * { color: #fff !important; }
        button[kind="primary"]:hover { background: var(--accent-ink) !important; border-color: var(--accent-ink) !important; }
        .stButton button:not([kind="primary"]), .stDownloadButton button {
            background: #fff !important; border: 1px solid var(--line-strong) !important;
            color: var(--ink) !important; border-radius: 8px; font-weight: 500;
        }
        .stButton button:not([kind="primary"]):hover, .stDownloadButton button:hover {
            border-color: var(--accent) !important; color: var(--accent) !important;
        }
        button:focus-visible { outline: 2px solid var(--accent) !important; outline-offset: 2px; }

        [data-testid="stFileUploaderDropzone"] { background: #fafcfb; border: 1.5px dashed var(--line-strong); border-radius: 10px; }
        [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 8px; overflow: hidden; }
        [data-testid="stExpander"] { border: 1px solid var(--line) !important; border-radius: 10px !important; background: #fff; }
        [data-testid="stAlert"] { border-radius: 10px; }

        /* ---------- Explicit light-mode text contrast ---------- */
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] p:not(.psub),
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] li,
        [data-testid="stMain"] [data-testid="stWidgetLabel"] * { color: var(--text) !important; }
        .st-key-nav [data-testid="stRadioOption"][data-selected="true"] p,
        .st-key-sales_gran [data-testid="stRadioOption"][data-selected="true"] p { color: var(--accent-ink) !important; }
        .st-key-nav [data-testid="stRadioOption"]:not([data-selected="true"]) p,
        .st-key-sales_gran [data-testid="stRadioOption"]:not([data-selected="true"]) p { color: var(--muted) !important; }
        [data-testid="stMain"] [data-testid="stCaptionContainer"] p { color: var(--muted) !important; }
        [data-testid="stMain"] [data-testid="stFileUploaderDropzone"] * { color: var(--text) !important; }
        [data-testid="stMain"] [data-testid="stFileUploaderDropzone"] small { color: var(--muted) !important; }
        [data-testid="stMain"] [data-testid="stExpander"] summary,
        [data-testid="stMain"] [data-testid="stExpander"] summary * { color: var(--ink) !important; }
        [data-testid="stMain"] [data-testid="stAlert"] * { color: var(--ink) !important; }
        [data-baseweb="select"] input,
        [data-baseweb="popover"] [role="option"] * { color: var(--ink) !important; }
        [data-testid="stMain"] [data-testid="stSlider"] * { color: var(--text) !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Backend integration adapters (src/ -> UI schema)
# ---------------------------------------------------------------------------
_TO_UI = {
    "date": "Date",
    "month": "Date",
    "year": "Year",
    "product": "Product",
    "category": "Category",
    "sales": "Sales",
    "revenue": "Revenue",
    "expenses": "Expenses",
    "profit": "Profit",
    "profit_margin_pct": "Margin %",
}
_TO_SRC = {
    "Date": "date",
    "Product": "product",
    "Category": "category",
    "Sales": "sales",
    "Revenue": "revenue",
    "Expenses": "expenses",
    "Profit": "profit",
}


def _to_ui_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.rename(columns={k: v for k, v in _TO_UI.items() if k in df.columns}).copy()
    if "Date" in out.columns:
        out["Date"] = pd.to_datetime(out["Date"])
    if "Profit" not in out.columns and {"Revenue", "Expenses"}.issubset(out.columns):
        out["Profit"] = out["Revenue"] - out["Expenses"]
    keep = [c for c in ["Date", "Product", "Sales", "Revenue", "Expenses", "Profit"] if c in out.columns]
    extra = [c for c in out.columns if c not in keep and c != "Category"]
    return out[keep + extra] if keep else out


def _to_src_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.rename(columns={k: v for k, v in _TO_SRC.items() if k in df.columns}).copy()
    if "date" in out.columns:
        out["date"] = pd.to_datetime(out["date"])
    if "profit" not in out.columns and {"revenue", "expenses"}.issubset(out.columns):
        out["profit"] = out["revenue"] - out["expenses"]
    return out


@st.cache_data
def generate_sample_data() -> pd.DataFrame:
    """Load the deterministic sample dataset from src.sample_data in UI schema."""
    cleaned, _ = validate_and_clean_data(generate_src_sample_data())
    return _to_ui_df(cleaned)


def validate_uploaded_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Validate, clean, and deduplicate uploaded business records via src.data_processor."""
    cleaned, report = validate_and_clean_data(df)
    excluded = int(report["initial_rows"]) - int(report["final_rows"])
    return _to_ui_df(cleaned), excluded


def aggregate_monthly(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate monthly totals via src.analyzer.analyze_monthly_trends."""
    monthly = analyze_monthly_trends(_to_src_df(df))
    return _to_ui_df(monthly)[["Date", "Sales", "Revenue", "Expenses", "Profit"]]


def aggregate_products(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate product performance via src.analyzer.analyze_product_performance."""
    prod = analyze_product_performance(_to_src_df(df))
    return _to_ui_df(prod)[["Product", "Sales", "Revenue", "Expenses", "Profit", "Margin %"]]


def load_initial_data() -> Tuple[pd.DataFrame, str]:
    """Load persisted records from SQLite, falling back to the sample dataset."""
    db_df = load_records()
    if not db_df.empty:
        return _to_ui_df(db_df), "SQLite database"
    return generate_sample_data(), SAMPLE_LABEL


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
_card_seq = 0


def card():
    """Bordered container with a stable CSS hook (falls back on older Streamlit)."""
    global _card_seq
    _card_seq += 1
    try:
        return st.container(border=True, key=f"card_{_card_seq}")
    except TypeError:
        return st.container(border=True)


def esc(value) -> str:
    return html.escape(str(value), quote=True)


def html_block(markup: str) -> None:
    """Render HTML as one line so Markdown never mistakes indentation for a code block."""
    st.markdown(re.sub(r"\s*\n\s*", "", markup).strip(), unsafe_allow_html=True)


def spacer(px: int = 16) -> None:
    html_block(f'<div style="height:{px}px"></div>')


def _indian_group(n: int) -> str:
    s = str(abs(int(n)))
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    groups: List[str] = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return ",".join(groups + [tail])


def format_inr(value: float) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    sign = "-" if round(value) < 0 else ""
    return f"{sign}₹{_indian_group(round(value))}"


def format_inr_compact(value: float) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    a, sign = abs(value), "-" if value < 0 else ""

    def trim(x: float, d: int) -> str:
        return f"{x:.{d}f}".rstrip("0").rstrip(".") if d else f"{x:.0f}"

    if a >= 1e7:
        return f"{sign}₹{trim(a / 1e7, 2)} Cr"
    if a >= 1e5:
        return f"{sign}₹{trim(a / 1e5, 2)} L"
    if a >= 1e3:
        return f"{sign}₹{trim(a / 1e3, 1)}K"
    return f"{sign}₹{trim(a, 0)}"


def pct_change(cur: float, prev: float) -> Optional[float]:
    if prev is None or cur is None or not np.isfinite(prev) or not np.isfinite(cur) or prev == 0:
        return None
    return (cur - prev) / abs(prev) * 100


def delta_chip(change: Optional[float], invert: bool = False, unit: str = "%") -> Tuple[str, str]:
    if change is None or not np.isfinite(change):
        return "", "flat"
    if abs(change) < 0.05:
        return f"0.0{unit}", "flat"
    up = change > 0
    tone = "pos" if (up != invert) else "neg"
    return f"{'▲' if up else '▼'} {abs(change):.1f}{unit}", tone


def sparkline(values, color: str, w: int = 88, h: int = 30) -> str:
    v = np.asarray(list(values)[-18:], dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return ""
    lo, hi = v.min(), v.max()
    span = (hi - lo) or 1.0
    xs = np.linspace(2, w - 3, len(v))
    ys = h - 4 - (v - lo) / span * (h - 8)
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    return (
        f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" aria-hidden="true">'
        f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.7" '
        f'stroke-linejoin="round" stroke-linecap="round"/>'
        f'<circle cx="{xs[-1]:.1f}" cy="{ys[-1]:.1f}" r="2.6" fill="{color}"/></svg>'
    )


def hex_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


# ---------------------------------------------------------------------------
# UI building blocks
# ---------------------------------------------------------------------------
def page_header(title: str, subtitle: str) -> None:
    html_block(
        f'<div class="phead"><div class="ptitle">{esc(title)}</div>'
        f'<p class="psub">{esc(subtitle)}</p></div>'
    )


def kpi_band(items: List[Dict]) -> None:
    cells = []
    for it in items:
        spark = sparkline(it["spark"], it.get("color", P["accent"])) if it.get("spark") is not None else ""
        delta = f'<span class="kdelta {it.get("tone", "flat")}">{esc(it["delta"])}</span>' if it.get("delta") else ""
        note = f'<span class="knote">{esc(it["note"])}</span>' if it.get("note") else ""
        cells.append(
            f'<div class="kcell"><div class="klabel">{esc(it["label"])}</div>'
            f'<div class="kvalue" title="{esc(it["value"])}">{esc(it["value"])}</div>'
            f'<div class="kfoot"><div class="kmeta">{delta}{note}</div>{spark}</div></div>'
        )
    html_block(f'<div class="kband" style="--n:{len(items)}">{"".join(cells)}</div>')


def financial_kpis(df: pd.DataFrame, monthly: pd.DataFrame) -> List[Dict]:
    rev, exp, profit = df["Revenue"].sum(), df["Expenses"].sum(), df["Profit"].sum()
    margin = (100 * profit / rev) if rev else None
    two = len(monthly) >= 2
    note = "vs prior month" if two else "Single month in range"

    def mom(col: str, invert: bool = False) -> Tuple[str, str]:
        if not two:
            return "", "flat"
        return delta_chip(pct_change(monthly[col].iloc[-1], monthly[col].iloc[-2]), invert)

    margin_series = (monthly["Profit"] / monthly["Revenue"].replace(0, np.nan) * 100).to_numpy()
    m_delta, m_tone = "", "flat"
    if two and np.isfinite(margin_series[-1]) and np.isfinite(margin_series[-2]):
        m_delta, m_tone = delta_chip(margin_series[-1] - margin_series[-2], unit=" pp")

    rd, rt = mom("Revenue")
    ed, et = mom("Expenses", invert=True)
    pd_, pt = mom("Profit")
    return [
        dict(label="Revenue", value=format_inr(rev), delta=rd, tone=rt, note=note,
             spark=monthly["Revenue"], color=P["accent"]),
        dict(label="Operating expenses", value=format_inr(exp), delta=ed, tone=et, note=note,
             spark=monthly["Expenses"], color=P["warn"]),
        dict(label="Net profit", value=format_inr(profit), delta=pd_, tone=pt, note=note,
             spark=monthly["Profit"], color=P["pos"]),
        dict(label="Profit margin", value=f"{margin:.1f}%" if margin is not None else "n/a",
             delta=m_delta, tone=m_tone, note=note, spark=margin_series, color=P["blue"]),
    ]


def build_insights(df: pd.DataFrame, monthly: pd.DataFrame, prod: pd.DataFrame) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    rev = df["Revenue"].sum()
    if len(monthly) >= 2:
        ch = pct_change(monthly["Revenue"].iloc[-1], monthly["Revenue"].iloc[-2])
        if ch is not None:
            label = monthly["Date"].iloc[-1].strftime("%b %Y")
            out.append((
                "pos" if ch >= 0 else "neg",
                f"Revenue in {label} was {format_inr_compact(monthly['Revenue'].iloc[-1])}, "
                f"{abs(ch):.1f}% {'above' if ch >= 0 else 'below'} the month before.",
            ))
    if rev > 0 and not prod.empty:
        top = prod.sort_values("Revenue", ascending=False).iloc[0]
        share = top["Revenue"] / rev * 100
        warn = share >= 60 and len(prod) > 1
        out.append((
            "warn" if warn else "flat",
            f"{top['Product']} brings in {share:.0f}% of revenue."
            + (" That is a lot riding on one product." if warn else ""),
        ))
    if len(prod) > 1:
        best, worst = prod.sort_values("Margin %").iloc[-1], prod.sort_values("Margin %").iloc[0]
        out.append((
            "flat",
            f"{best['Product']} has the best margin at {best['Margin %']:.1f}%. "
            f"{worst['Product']} has the thinnest at {worst['Margin %']:.1f}%.",
        ))
    if len(monthly) >= 6:
        first, last = monthly.head(3), monthly.tail(3)
        rg = pct_change(last["Revenue"].mean(), first["Revenue"].mean())
        eg = pct_change(last["Expenses"].mean(), first["Expenses"].mean())
        if rg is not None and eg is not None:
            if eg > rg + 2:
                out.append(("neg", f"Expenses grew {eg:.0f}% against {rg:.0f}% for revenue (first three months vs last three)."))
            else:
                out.append(("pos", f"Revenue grew {rg:.0f}% and expenses {eg:.0f}% (first three months vs last three)."))
    return out


def highlights_card(items: List[Tuple[str, str]], title: str = "Highlights") -> None:
    with card():
        html_block(f'<div class="ctitle">{esc(title)}</div><div class="csub">Plain-language read of the selected data</div>')
        if items:
            html_block('<ul class="hl">' + "".join(f'<li class="{t}">{esc(s)}</li>' for t, s in items) + "</ul>")
        else:
            st.caption("Not enough data in this range to summarize.")


def chart_card(title: str, subtitle: str, fig: go.Figure) -> None:
    with card():
        html_block(f'<div class="ctitle">{esc(title)}</div><div class="csub">{esc(subtitle)}</div>')
        st.plotly_chart(fig, theme=None, config=PLOT_CONFIG, **STRETCH)


def table_card(title: str, subtitle: str = "") -> None:
    sub = f'<div class="csub">{esc(subtitle)}</div>' if subtitle else ""
    html_block(f'<div class="ctitle">{esc(title)}</div>{sub}')


def column_config(margin_bar: bool = False, margin_min: float = 0.0) -> dict:
    cfg = {
        "Date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
        "Sales": st.column_config.NumberColumn("Units sold", format=NUM_FMT),
        "Revenue": st.column_config.NumberColumn("Revenue (₹)", format=NUM_FMT),
        "Expenses": st.column_config.NumberColumn("Expenses (₹)", format=NUM_FMT),
        "Profit": st.column_config.NumberColumn("Net profit (₹)", format=NUM_FMT),
        "Margin %": st.column_config.NumberColumn("Margin", format="%.1f%%"),
    }
    if margin_bar:
        cfg["Margin %"] = st.column_config.ProgressColumn(
            "Margin", format="%.1f%%", min_value=float(min(0.0, margin_min)), max_value=100.0
        )
    return cfg


def show_df(df: pd.DataFrame, **kwargs) -> None:
    st.dataframe(df, hide_index=True, **STRETCH, **kwargs)


# ---------------------------------------------------------------------------
# Chart system
# ---------------------------------------------------------------------------
def _nice_step(span: float, n: int = 5) -> float:
    raw = max(span, 1e-9) / n
    mag = 10 ** np.floor(np.log10(raw))
    for m in (1, 2, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag


def _primary_arrays(fig: go.Figure, axis: str) -> List[np.ndarray]:
    arrays = []
    for t in fig.data:
        if t.type not in ("scatter", "bar") or getattr(t, "hoverinfo", None) == "skip":
            continue
        if getattr(t, f"{axis}axis", None) not in (None, axis):
            continue
        v = getattr(t, axis, None)
        if v is None:
            continue
        a = pd.to_numeric(pd.Series(np.asarray(v).ravel()), errors="coerce").to_numpy(dtype=float)
        a = a[np.isfinite(a)]
        if a.size:
            arrays.append(a)
    return arrays


def apply_money_axis(fig: go.Figure, axis: str = "y", stacked: bool = False, zero: bool = True, pad: float = 0.0) -> None:
    """Tick labels in lakh / crore with sensible round steps."""
    arrays = _primary_arrays(fig, axis)
    if not arrays:
        return
    hi = sum(a.max() for a in arrays) if stacked else max(a.max() for a in arrays)
    lo = min(a.min() for a in arrays)
    if zero:
        lo, hi = min(lo, 0.0), max(hi, 0.0)
    else:
        margin = (hi - lo) * 0.1 or abs(hi) * 0.1 or 1.0
        lo, hi = lo - margin, hi + margin
    step = _nice_step(hi - lo or 1.0)
    start, end = np.floor(lo / step) * step, np.ceil(hi / step) * step
    ticks = np.arange(start, end + step / 2, step)
    target = fig.layout.yaxis if axis == "y" else fig.layout.xaxis
    target.update(
        tickvals=list(ticks),
        ticktext=[format_inr_compact(v) for v in ticks],
        range=[float(start), float(end + step * pad)],
    )


def apply_hover(fig: go.Figure, kind: str, axis: str = "y") -> None:
    for t in fig.data:
        if t.type not in ("scatter", "bar") or getattr(t, "hoverinfo", None) == "skip":
            continue
        if getattr(t, f"{axis}axis", None) not in (None, axis):
            continue
        vals = pd.to_numeric(pd.Series(np.asarray(getattr(t, axis)).ravel()), errors="coerce").to_numpy(dtype=float)
        if kind == "money":
            t.customdata = np.array([format_inr(v) for v in vals])
        elif kind == "count":
            t.customdata = np.array([f"{v:,.0f}" if np.isfinite(v) else "" for v in vals])
        elif kind == "pct":
            t.customdata = np.array([f"{v:+.1f}%" if np.isfinite(v) else "" for v in vals])
        else:
            continue
        label = "%{y}" if axis == "x" else "%{fullData.name}"
        t.hovertemplate = f"{label}: %{{customdata}}<extra></extra>"


def finish(
    fig: go.Figure,
    *,
    kind: str = "money",
    height: int = 330,
    hovermode: str = "x unified",
    xfmt: Optional[str] = "%b %y",
    hoverfmt: Optional[str] = "%B %Y",
    stacked: bool = False,
    zero: bool = True,
    axis: str = "y",
    legend: bool = True,
) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=P["text"], size=12),
        margin=dict(l=4, r=8, t=8, b=4),
        height=height,
        hovermode=hovermode,
        hoverlabel=dict(bgcolor="#ffffff", bordercolor=P["line_strong"], font=dict(family=FONT, color=P["ink"], size=12)),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=12, color=P["text"]), title_text=""),
        bargap=0.35,
    )
    horizontal = axis == "x"
    fig.update_xaxes(
        showgrid=horizontal, gridcolor=P["grid"], zeroline=False,
        linecolor=P["line_strong"] if not horizontal else "rgba(0,0,0,0)",
        tickfont=dict(color=P["muted"], size=11.5), automargin=True, title_text="",
    )
    fig.update_yaxes(
        showgrid=not horizontal, gridcolor=P["grid"], zeroline=not horizontal, zerolinecolor=P["line_strong"],
        linecolor="rgba(0,0,0,0)", tickfont=dict(color=P["muted"], size=11.5), automargin=True, title_text="",
    )
    if xfmt and not horizontal:
        fig.update_xaxes(tickformat=xfmt, hoverformat=hoverfmt)
        xs = []
        for t in fig.data:
            if t.type in ("scatter", "bar") and getattr(t, "x", None) is not None and len(t.x):
                try:
                    xs.append(pd.to_datetime(pd.Series(np.asarray(t.x).ravel())))
                except (ValueError, TypeError):
                    xs = []
                    break
        if xs:
            lo, hi = min(x.min() for x in xs), max(x.max() for x in xs)
            fig.update_xaxes(range=[lo - pd.Timedelta(days=16), hi + pd.Timedelta(days=16)])
    if kind == "money":
        apply_hover(fig, "money", axis)
        apply_money_axis(fig, axis, stacked=stacked, zero=zero, pad=0.55 if horizontal else 0.0)
    elif kind in ("count", "pct"):
        apply_hover(fig, kind, axis)
    return fig


def product_colors(raw: pd.DataFrame) -> Dict[str, str]:
    return {p: CHART_COLORS[i % len(CHART_COLORS)] for i, p in enumerate(sorted(raw["Product"].unique()))}


def fig_revenue(monthly: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=monthly["Date"], y=monthly["Revenue"], name="Revenue", mode="lines",
                    line=dict(color=P["accent"], width=2.4), fill="tozeroy", fillcolor=hex_rgba(P["accent"], 0.10))
    if len(monthly) >= 4:
        fig.add_scatter(x=monthly["Date"], y=monthly["Revenue"].rolling(3).mean(), name="3-month average",
                        mode="lines", line=dict(color=P["ink"], width=1.5, dash="dot"))
    fig.add_scatter(x=monthly["Date"].iloc[[-1]], y=monthly["Revenue"].iloc[[-1]], mode="markers",
                    marker=dict(color=P["accent"], size=8, line=dict(color="#fff", width=2)),
                    showlegend=False, hoverinfo="skip")
    return finish(fig, kind="money")


def fig_donut(prod: pd.DataFrame, colors: Dict[str, str]) -> go.Figure:
    prod = prod.sort_values("Revenue", ascending=False)
    fig = go.Figure(go.Pie(
        labels=prod["Product"], values=prod["Revenue"], hole=0.68, sort=False, direction="clockwise",
        marker=dict(colors=[colors.get(p, P["muted"]) for p in prod["Product"]], line=dict(color="#fff", width=2)),
        textinfo="none", customdata=[format_inr(v) for v in prod["Revenue"]],
        hovertemplate="%{label}: %{customdata} (%{percent})<extra></extra>",
        domain=dict(x=[0.05, 0.95], y=[0.14, 1.0]),
    ))
    fig.add_annotation(text=f"<b style='font-size:18px;color:{P['ink']}'>{format_inr_compact(prod['Revenue'].sum())}</b>"
                            f"<br><span style='color:{P['muted']}'>total revenue</span>",
                       x=0.5, y=0.57, showarrow=False, font=dict(family=FONT, size=12))
    fig.update_layout(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family=FONT, color=P["text"], size=12), margin=dict(l=4, r=4, t=8, b=4), height=250,
                      hoverlabel=dict(bgcolor="#fff", bordercolor=P["line_strong"], font=dict(family=FONT, color=P["ink"])),
                      legend=dict(orientation="h", yanchor="top", y=0.08, xanchor="center", x=0.5))
    return fig


# ---------------------------------------------------------------------------
# Shell: top bar, filters, state
# ---------------------------------------------------------------------------
def render_topbar(raw: pd.DataFrame) -> str:
    c1, c2, c3 = st.columns([1.15, 6.3, 1.9], vertical_alignment="center", gap="small")
    with c1:
        html_block(
            '<div class="brand"><div class="brand-mark"><svg width="18" height="18" viewBox="0 0 18 18" fill="none">'
            '<path d="M2 13l4-4.5 3 2.5 6-7" stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
            '</svg></div><div class="brand-name">FinSight</div></div>'
        )
    with c2:
        page = st.radio("Navigation", list(NAV_LABELS), format_func=lambda p: NAV_LABELS[p],
                        horizontal=True, label_visibility="collapsed", key="nav")
    with c3:
        source = st.session_state.source
        sample = source == SAMPLE_LABEL
        name = source if len(source) <= 26 else source[:23] + "..."
        html_block(
            f'<div class="status"><div class="chip {"sample" if sample else ""}" title="{esc(source)}">'
            f'<span class="dot"></span>{esc(name)}<span class="sub">{len(raw):,} records</span></div></div>'
        )
    html_block('<div class="topbar-rule"></div>')
    return page


def go_to(page: str) -> None:
    st.session_state["nav"] = page


def apply_dataset(df: pd.DataFrame, source: str, message: str) -> None:
    # Persist cleaned records to SQLite via src.database.save_records
    save_records(_to_src_df(df))
    st.session_state.data = df
    st.session_state.source = source
    st.session_state["flash"] = message
    for k in FILTER_KEYS:
        st.session_state.pop(k, None)
    st.session_state["nav"] = "Overview"


def render_filters(raw: pd.DataFrame) -> Optional[pd.DataFrame]:
    ss = st.session_state
    products = sorted(raw["Product"].unique())
    min_d, max_d = raw["Date"].min().date(), raw["Date"].max().date()

    ss["f_products"] = [p for p in ss.get("f_products", products) if p in products]
    if ss.get("f_period") not in PERIODS:
        ss["f_period"] = PERIODS[0]
    cur = ss.get("f_dates")
    try:
        valid = cur is not None and all(min_d <= d <= max_d for d in cur)
    except TypeError:
        valid = False
    if not valid:
        ss["f_dates"] = (min_d, max_d)

    f1, f2, f3 = st.columns([3, 1.6, 2.2])
    selected = f1.multiselect("Products", products, key="f_products")
    period = f2.selectbox("Period", PERIODS, key="f_period")

    if period == "Custom range":
        with f3:
            picked = st.date_input("Dates", min_value=min_d, max_value=max_d, key="f_dates")
        if not (isinstance(picked, (tuple, list)) and len(picked) == 2):
            st.info("Pick both a start date and an end date.")
            return None
        start, end = picked
    else:
        months = {"Last 12 months": 12, "Last 6 months": 6, "Last 3 months": 3}.get(period)
        end = max_d
        start = min_d
        if months:
            start = (pd.Timestamp(max_d).to_period("M").to_timestamp() - pd.DateOffset(months=months - 1)).date()
            start = max(start, min_d)

    if not selected:
        st.warning("Select at least one product to see results.")
        return None
    out = raw[raw["Product"].isin(selected) & raw["Date"].dt.date.between(start, end)].copy()
    if out.empty:
        st.warning("No records match these filters. Widen the period or add products.")
        return None
    html_block(
        f'<div class="scope">Showing {len(out):,} records from {pd.Timestamp(start):%b %Y} to {pd.Timestamp(end):%b %Y}.</div>'
    )
    return out


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def render_home(raw: pd.DataFrame) -> None:
    monthly = aggregate_monthly(raw)
    prod = aggregate_products(raw)
    page_header(
        "Overview",
        f"Revenue, profit and demand for {raw['Date'].min():%b %Y} to {raw['Date'].max():%b %Y}, across {raw['Product'].nunique()} products.",
    )
    if st.session_state.source == SAMPLE_LABEL:
        html_block('<div class="notice">You are looking at sample data. Upload your own ledger in Data to see your numbers.</div>')
    kpi_band(financial_kpis(raw, monthly))
    spacer(16)
    left, right = st.columns([3, 2])
    with left:
        chart_card("Monthly revenue", "Revenue with a 3-month average to smooth out noise", fig_revenue(monthly))
    with right:
        highlights_card(build_insights(raw, monthly, prod))
        spacer(12)
        with card():
            html_block('<div class="ctitle">Where to next</div>')
            actions = [
                ("Dashboard", "Revenue mix and product margins", "Overview", "primary"),
                ("Forecast", "Project unit sales with a backtest", "Forecast studio", "secondary"),
                ("Data", "Upload or replace your ledger", "Data workspace", "secondary"),
            ]
            for i, (title, desc, target, kind) in enumerate(actions):
                a, b = st.columns([3, 1.1], vertical_alignment="center")
                a.markdown(f"**{title}**  \n<span style='color:{P['muted']};font-size:13px'>{desc}</span>", unsafe_allow_html=True)
                b.button("Open", key=f"home_go_{i}", on_click=go_to, args=(target,), type=kind, **STRETCH)


def render_data_workspace(raw: pd.DataFrame) -> None:
    page_header("Data", "Upload a ledger, check it, and make it the active dataset.")
    left, right = st.columns([3, 2])

    with left:
        with card():
            html_block('<div class="ctitle">Upload a ledger</div><div class="csub">CSV or Excel with these five columns</div>')
            html_block(
                '<table class="schema"><thead><tr><th>Column</th><th>What it holds</th><th>Example</th></tr></thead><tbody>'
                "<tr><td>Date</td><td>Day or month of the record</td><td>2026-03-01</td></tr>"
                "<tr><td>Product</td><td>Product or SKU name</td><td>Laptop</td></tr>"
                "<tr><td>Sales</td><td>Units sold</td><td>42</td></tr>"
                "<tr><td>Revenue</td><td>Revenue in rupees</td><td>1890000</td></tr>"
                "<tr><td>Expenses</td><td>Cost in rupees</td><td>1470000</td></tr></tbody></table>"
            )
            uploaded = st.file_uploader("Ledger file", type=["csv", "xlsx", "xls"], label_visibility="collapsed")
            if uploaded is not None:
                try:
                    df_in = load_uploaded_file(uploaded.getvalue(), uploaded.name)
                    cleaned, excluded = validate_uploaded_data(df_in)
                    spacer(8)
                    kpi_band([
                        dict(label="Rows in file", value=f"{len(df_in):,}"),
                        dict(label="Valid records", value=f"{len(cleaned):,}", tone="pos", delta="Ready to use"),
                        dict(label="Excluded", value=f"{excluded:,}",
                             delta="Invalid or duplicate rows" if excluded else "Nothing removed",
                             tone="neg" if excluded else "flat"),
                    ])
                    spacer(10)
                    st.caption("Preview of the first 100 valid rows")
                    show_df(cleaned.head(100), column_config=column_config())
                    st.button("Use this dataset", type="primary", key="apply_upload", on_click=apply_dataset,
                              args=(cleaned, uploaded.name, f"Saved {len(cleaned):,} records from {uploaded.name} to SQLite."))
                except Exception as exc:
                    st.error(f"Could not use this file: {exc}. Fix the issue in your file and upload it again.")

    with right:
        with card():
            html_block('<div class="ctitle">Active dataset</div>')
            html_block(
                '<dl class="facts">'
                f"<div><dt>Source</dt><dd>{esc(st.session_state.source)}</dd></div>"
                f"<div><dt>Records</dt><dd>{len(raw):,}</dd></div>"
                f"<div><dt>Products</dt><dd>{raw['Product'].nunique()}</dd></div>"
                f"<div><dt>Coverage</dt><dd>{raw['Date'].min():%b %Y} to {raw['Date'].max():%b %Y}</dd></div>"
                f"<div><dt>Total revenue</dt><dd>{format_inr(raw['Revenue'].sum())}</dd></div></dl>"
            )
            spacer(8)
            st.download_button("Download template CSV", generate_sample_data().to_csv(index=False),
                               "sample_business_data.csv", "text/csv", **STRETCH)
            st.button("Switch back to sample data", key="restore_sample", **STRETCH, on_click=apply_dataset,
                      args=(generate_sample_data(), SAMPLE_LABEL, "Switched back to the sample dataset."))

    spacer(12)
    with card():
        table_card("Active records", f"{len(raw):,} rows currently powering every page")
        show_df(raw, column_config=column_config())


def render_dashboard(f, monthly, prod, colors) -> None:
    kpi_band(financial_kpis(f, monthly))
    spacer(16)
    c1, c2 = st.columns([3, 2])
    with c1:
        chart_card("Monthly revenue", "Revenue with a 3-month average", fig_revenue(monthly))
    with c2:
        highlights_card(build_insights(f, monthly, prod))
    spacer(12)
    c3, c4 = st.columns([2, 3])
    with c3:
        if prod["Revenue"].sum() > 0:
            chart_card("Revenue mix", "Share of revenue by product", fig_donut(prod, colors))
        else:
            st.info("No revenue recorded for these filters.")
    with c4:
        with card():
            table_card("Product performance", "Sorted by revenue")
            t = prod.sort_values("Revenue", ascending=False)[["Product", "Sales", "Revenue", "Profit", "Margin %"]]
            show_df(t, column_config=column_config(margin_bar=True, margin_min=t["Margin %"].min()))


def render_financials(f, monthly, prod, colors) -> None:
    kpi_band(financial_kpis(f, monthly))
    spacer(16)
    tab1, tab2 = st.tabs(["Charts", "Monthly ledger"])
    with tab1:
        spacer(6)
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure()
            fig.add_bar(x=monthly["Date"], y=monthly["Revenue"], name="Revenue", marker_color=P["accent"])
            fig.add_bar(x=monthly["Date"], y=monthly["Expenses"], name="Expenses", marker_color=hex_rgba(P["warn"], 0.85))
            fig.update_layout(barmode="group", bargap=0.3)
            chart_card("Revenue vs expenses", "Monthly totals", finish(fig))
        with c2:
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_bar(x=monthly["Date"], y=monthly["Profit"], name="Net profit",
                        marker_color=[P["accent"] if v >= 0 else P["neg"] for v in monthly["Profit"]], secondary_y=False)
            margin = (monthly["Profit"] / monthly["Revenue"].replace(0, np.nan) * 100)
            fig.add_scatter(x=monthly["Date"], y=margin, name="Margin %", mode="lines+markers",
                            line=dict(color=P["warn"], width=2), marker=dict(size=5),
                            hovertemplate="Margin: %{y:.1f}%<extra></extra>", secondary_y=True)
            finish(fig)
            m_hi = float(np.nanmax(margin.to_numpy())) if margin.notna().any() else 10.0
            m_step = _nice_step(max(m_hi * 1.15, 10.0), 4)
            fig.update_yaxes(secondary_y=True, showgrid=False, zeroline=False, ticksuffix="%", tickformat=".0f",
                             range=[0, m_step * 4], dtick=m_step)
            chart_card("Net profit and margin", "Bars show profit, the line shows margin", fig)
    with tab2:
        spacer(6)
        led = monthly.assign(**{"Margin %": np.where(monthly["Revenue"] > 0, monthly["Profit"] / monthly["Revenue"] * 100, 0.0)})
        cfg = column_config()
        cfg["Date"] = st.column_config.DateColumn("Month", format="MMM YYYY")
        show_df(led, column_config=cfg)
        st.download_button("Download monthly ledger", led.to_csv(index=False), "monthly_ledger.csv", "text/csv")


def render_products(f, monthly, prod, colors) -> None:
    def pick(col: str, fn: str = "max") -> pd.Series:
        return prod.loc[prod[col].idxmax() if fn == "max" else prod[col].idxmin()]

    rev_total = prod["Revenue"].sum()
    mu, hp, bm, lu = pick("Sales"), pick("Profit"), pick("Margin %"), pick("Sales", "min")
    kpi_band([
        dict(label="Most units sold", value=str(mu["Product"]), note=f"{mu['Sales']:,.0f} units"),
        dict(label="Highest profit", value=str(hp["Product"]), note=format_inr(hp["Profit"])),
        dict(label="Best margin", value=str(bm["Product"]), note=f"{bm['Margin %']:.1f}% of revenue"),
        dict(label="Fewest units sold", value=str(lu["Product"]), note=f"{lu['Sales']:,.0f} units, {lu['Revenue'] / rev_total * 100 if rev_total else 0:.0f}% of revenue"),
    ])
    spacer(16)
    sel, _ = st.columns([1, 2])
    metric = sel.selectbox("Rank products by", ["Revenue", "Profit", "Sales", "Expenses", "Margin %"],
                           format_func=lambda m: {"Sales": "Units sold", "Margin %": "Margin"}.get(m, m), key="prod_metric")
    d = prod.sort_values(metric)
    c1, c2 = st.columns(2)
    with c1:
        if metric == "Sales":
            labels, kind = [f"{v:,.0f}" for v in d[metric]], "count"
        elif metric == "Margin %":
            labels, kind = [f"{v:.1f}%" for v in d[metric]], "pct"
        else:
            labels, kind = [format_inr_compact(v) for v in d[metric]], "money"
        vals = d[metric].to_numpy()
        fig = go.Figure(go.Bar(
            x=vals, y=d["Product"], orientation="h", name=metric, text=labels, textposition="outside", cliponaxis=False,
            marker_color=[P["accent"] if i == len(d) - 1 else "#9cc7c2" for i in range(len(d))],
            customdata=[format_inr(v) if kind == "money" else l for v, l in zip(vals, labels)],
            hovertemplate="%{y}: %{customdata}<extra></extra>",
        ))
        finish(fig, kind="none", hovermode="closest", xfmt=None, axis="x", legend=False, height=max(230, 70 * len(d) + 40))
        if kind == "money":
            apply_money_axis(fig, "x", pad=0.55)
        else:
            fig.update_xaxes(range=[min(0, vals.min()), vals.max() * 1.18 if vals.max() > 0 else 1])
        chart_card(f"Products ranked by {({'Sales': 'units sold', 'Margin %': 'margin'}).get(metric, metric.lower())}", "Leader highlighted", fig)
    with c2:
        mp = (f.assign(Month=f["Date"].dt.to_period("M").dt.to_timestamp())
              .groupby(["Month", "Product"], as_index=False)["Revenue"].sum())
        fig = go.Figure()
        for p, g in mp.groupby("Product"):
            c = colors.get(p, P["muted"])
            fig.add_scatter(x=g["Month"], y=g["Revenue"], name=p, stackgroup="one", mode="lines",
                            line=dict(width=0.8, color=c), fillcolor=hex_rgba(c, 0.8))
        finish(fig, stacked=True, height=max(230, 70 * len(d) + 40))
        chart_card("Revenue by product over time", "Stacked monthly revenue", fig)
    spacer(12)
    with card():
        table_card("All products")
        t = prod.sort_values(metric, ascending=False)
        show_df(t, column_config=column_config(margin_bar=True, margin_min=t["Margin %"].min()))


def render_sales(f, monthly, prod, colors) -> None:
    gran = st.radio("View by", ["Monthly", "Yearly"], horizontal=True, key="sales_gran")
    if gran == "Monthly":
        trend, xfmt, hfmt, unit = monthly, "%b %y", "%B %Y", "month"
    else:
        yr = analyze_yearly_trends(_to_src_df(f))
        trend = _to_ui_df(yr)
        trend["Date"] = pd.to_datetime(trend["Year"].astype(int).astype(str), format="%Y")
        trend = trend[["Date", "Sales", "Revenue", "Expenses", "Profit"]]
        xfmt, hfmt, unit = "%Y", "%Y", "year"

    units = trend["Sales"].sum()
    best = trend.loc[trend["Sales"].idxmax()]
    growth = pct_change(trend["Revenue"].iloc[-1], trend["Revenue"].iloc[0]) if len(trend) >= 2 else None
    last_chg = pct_change(trend["Sales"].iloc[-1], trend["Sales"].iloc[-2]) if len(trend) >= 2 else None
    ud, ut = delta_chip(last_chg)
    kpi_band([
        dict(label="Units sold", value=f"{units:,.0f}", delta=ud, tone=ut, note=f"latest {unit} vs prior" if ud else "",
             spark=trend["Sales"], color=P["accent"]),
        dict(label=f"Average per {unit}", value=f"{trend['Sales'].mean():,.0f}", note="units"),
        dict(label=f"Peak {unit}", value=f"{best['Date']:{'%b %Y' if gran == 'Monthly' else '%Y'}}", note=f"{best['Sales']:,.0f} units"),
        dict(label="Revenue change, first to last", value=f"{growth:+.1f}%" if growth is not None else "n/a",
             note="across the selected range" if growth is not None else "Needs two periods"),
    ])
    spacer(16)
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure(go.Scatter(x=trend["Date"], y=trend["Sales"], name="Units sold", mode="lines+markers",
                                   line=dict(color=P["accent"], width=2.4), marker=dict(size=5)))
        chart_card("Units sold", f"Per {unit}", finish(fig, kind="count", xfmt=xfmt, hoverfmt=hfmt, zero=True, legend=False))
    with c2:
        fig = go.Figure()
        fig.add_scatter(x=trend["Date"], y=trend["Revenue"], name="Revenue", mode="lines+markers",
                        line=dict(color=P["accent"], width=2.4), marker=dict(size=5))
        fig.add_scatter(x=trend["Date"], y=trend["Profit"], name="Profit", mode="lines+markers",
                        line=dict(color=P["blue"], width=2.4), marker=dict(size=5))
        chart_card("Revenue and profit", f"Per {unit}", finish(fig, xfmt=xfmt, hoverfmt=hfmt))
    spacer(12)
    chg = trend["Revenue"].pct_change() * 100
    mask = chg.notna()
    if mask.any():
        fig = go.Figure(go.Bar(x=trend.loc[mask, "Date"], y=chg[mask], name="Revenue change",
                               marker_color=[P["accent"] if v >= 0 else P["neg"] for v in chg[mask]]))
        fig.update_yaxes(ticksuffix="%")
        chart_card(f"Revenue growth by {unit}", f"Change from the previous {unit}",
                   finish(fig, kind="pct", xfmt=xfmt, hoverfmt=hfmt, legend=False, height=260))
    with st.expander("View data table"):
        show_df(trend, column_config=column_config())


def render_forecast(f, monthly, prod, colors) -> None:
    c1, c2 = st.columns([1, 2])
    horizon = c1.slider("Forecast horizon (months)", 1, 12, 3, key="fc_horizon")
    c2.caption("Method: Scikit-learn comparison of Linear Regression, Random Forest, and Gradient Boosting "
               "on monthly unit sales with calendar, lag, and rolling features. The lowest-RMSE model is selected automatically.")

    try:
        result = train_and_forecast(_to_src_df(f), horizon=horizon, target_col="sales")
    except ValueError as exc:
        st.warning(str(exc))
        return

    metrics_df = result["metrics"]
    best_row = metrics_df.iloc[0]
    hist = result["historical"]
    eval_df = result["evaluation"]
    fc = result["forecast"]

    hist_dates = pd.to_datetime(hist["month"])
    y = hist["sales"].to_numpy(dtype=float)
    eval_dates = pd.to_datetime(eval_df["month"])
    test_pred = eval_df["predicted_sales"].to_numpy(dtype=float)
    resid_std = float(np.std(eval_df["sales"].to_numpy(dtype=float) - test_pred))

    future_dates = pd.to_datetime(fc["month"])
    pred = fc["predicted_sales"].to_numpy(dtype=float)
    upper = pred + 1.96 * resid_std
    lower = np.maximum(0, pred - 1.96 * resid_std)

    d, t = delta_chip(pct_change(pred.sum(), y[-horizon:].sum()) if len(y) >= horizon else None)
    spacer(8)
    kpi_band([
        dict(label=f"Projected units, next {horizon} mo", value=f"{pred.sum():,.0f}", delta=d, tone=t,
             note=f"vs last {horizon} mo ({result['best_model']})" if d else result["best_model"]),
        dict(label="Backtest MAE", value=f"{best_row['MAE']:,.1f}", note="units per month, average miss"),
        dict(label="Backtest RMSE", value=f"{best_row['RMSE']:,.1f}", note="penalizes large misses"),
        dict(label="Backtest MAPE", value=f"{best_row['MAPE (%)']:.1f}%" if np.isfinite(best_row["MAPE (%)"]) else "n/a",
             note="average miss as % of actual"),
    ])
    spacer(16)

    fig = go.Figure()
    fig.add_shape(type="rect", xref="x", yref="paper", x0=future_dates.iloc[0] - pd.Timedelta(days=15),
                  x1=future_dates.iloc[-1] + pd.Timedelta(days=15), y0=0, y1=1, fillcolor="rgba(15,118,110,0.05)", line_width=0, layer="below")
    fig.add_scatter(x=hist_dates, y=y, name="Actual", mode="lines+markers", line=dict(color=P["accent"], width=2.4), marker=dict(size=5))
    fig.add_scatter(x=eval_dates, y=test_pred, name="Backtest", mode="lines",
                    line=dict(color=P["warn"], width=1.8, dash="dot"))
    fig.add_scatter(x=[hist_dates.iloc[-1], future_dates.iloc[0]], y=[y[-1], pred[0]], mode="lines",
                    line=dict(color=P["blue"], width=1.6, dash="dash"), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=future_dates, y=upper, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=future_dates, y=lower, mode="lines", line=dict(width=0), fill="tonexty",
                    fillcolor="rgba(15,118,110,0.16)", name="95% range", hoverinfo="skip")
    fig.add_scatter(x=future_dates, y=pred, name="Forecast", mode="lines+markers",
                    line=dict(color=P["blue"], width=2.4, dash="dash"), marker=dict(size=6))
    fig.add_annotation(x=future_dates.iloc[0], y=1, yref="paper", text="Forecast", showarrow=False, xanchor="left",
                       yanchor="top", xshift=6, font=dict(size=11.5, color=P["muted"], family=FONT))
    finish(fig, kind="count", height=380, zero=True)
    fig.update_layout(legend=dict(traceorder="normal"))
    fig.update_traces(selector=dict(name="95% range"), hoverinfo="skip")
    chart_card("Monthly unit sales", f"Actual history, backtest ({result['best_model']}), and forecast with a 95% range", fig)

    out_df = pd.DataFrame({
        "Month": future_dates.dt.strftime("%b %Y"),
        "Estimated units": pred.round(1),
        "Lower (95%)": lower.round(1),
        "Upper (95%)": upper.round(1),
    })
    spacer(12)
    with card():
        table_card("Forecast table")
        show_df(out_df)
        st.download_button("Download forecast CSV", out_df.to_csv(index=False), "finsight_forecast.csv", "text/csv")

    with st.expander("Model comparison (holdout evaluation)"):
        show_df(metrics_df)


def render_reports(f, monthly, prod, colors) -> None:
    kpi_band(financial_kpis(f, monthly))
    spacer(16)
    t1, t2, t3 = st.tabs(["Records", "Monthly summary", "Product summary"])
    with t1:
        spacer(6)
        show_df(f, column_config=column_config())
        st.download_button("Download records", f.to_csv(index=False), "financial_report.csv", "text/csv")
    with t2:
        spacer(6)
        ms = monthly.assign(**{"Margin %": np.where(monthly["Revenue"] > 0, monthly["Profit"] / monthly["Revenue"] * 100, 0.0)})
        cfg = column_config()
        cfg["Date"] = st.column_config.DateColumn("Month", format="MMM YYYY")
        show_df(ms, column_config=cfg)
        st.download_button("Download monthly summary", ms.to_csv(index=False), "monthly_summary.csv", "text/csv")
    with t3:
        spacer(6)
        show_df(prod, column_config=column_config(margin_bar=True, margin_min=prod["Margin %"].min()))
        st.download_button("Download product summary", prod.to_csv(index=False), "product_report.csv", "text/csv")


ANALYTICS = {
    "Overview": ("Dashboard", "Revenue, profit and product mix for the selected period.", render_dashboard),
    "Financial performance": ("Financials", "Revenue, operating expenses and profit, month by month.", render_financials),
    "Product intelligence": ("Products", "Which products drive volume, profit and margin.", render_products),
    "Sales trends": ("Sales", "How unit demand and revenue have moved over time.", render_sales),
    "Forecast studio": ("Forecast", "A baseline projection of unit sales, checked against recent history.", render_forecast),
    "Reports": ("Reports", "Review the filtered records and download them.", render_reports),
}


def render_analytics_page(page: str, raw: pd.DataFrame) -> None:
    title, subtitle, renderer = ANALYTICS[page]
    page_header(title, subtitle)
    filtered = render_filters(raw)
    if filtered is None:
        return
    renderer(filtered, aggregate_monthly(filtered), aggregate_products(filtered), product_colors(raw))


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    inject_styles()

    if "data" not in st.session_state:
        st.session_state.data, st.session_state.source = load_initial_data()

    # Keep filter choices alive while the person visits pages that do not show filters.
    for k in FILTER_KEYS:
        if k in st.session_state:
            st.session_state[k] = st.session_state[k]

    raw = st.session_state.data.copy()
    raw["Profit"] = raw["Revenue"] - raw["Expenses"]

    page = render_topbar(raw)

    flash = st.session_state.pop("flash", None)
    if flash:
        st.toast(flash)

    if page == "Home":
        render_home(raw)
    elif page == "Data workspace":
        render_data_workspace(raw)
    else:
        render_analytics_page(page, raw)


if __name__ == "__main__":
    main()
