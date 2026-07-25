"""
Shared UI theme for the Streamlit app.

A single place for the colour palette, the injected CSS (typography, metric
"cards", sidebar watermark bar, section headers) and a couple of small render
helpers so every page looks like one coherent, professional product — no emoji.

Author: Mohamed Abualgasem (20240040270)
"""
from __future__ import annotations

import streamlit as st

# --- palette -----------------------------------------------------------------
AMBER = "#E8A200"      # primary series (NYC taxi accent)
AMBER_SOFT = "#FFF4DA"
NAVY = "#12263A"       # headings / dark bar
SLATE = "#33608C"      # secondary series (rates / lines)
INK = "#1A1D23"        # body text
MUTED = "#6B7280"      # captions
GREEN = "#1B998B"
RED = "#D64545"
LINE = "#E6E8EC"
SEQ = "YlOrBr"         # sequential scale for "coloured by value" charts

_CSS = f"""
<style>
/* tighten the page and hide default chrome for a cleaner demo */
#MainMenu, footer {{visibility: hidden;}}
[data-testid="stHeader"] {{background: transparent;}}
.block-container {{padding-top: 2.2rem; padding-bottom: 2rem; max-width: 1400px;}}

/* base type */
html, body, [class*="css"] {{
    font-family: "Segoe UI", "Inter", system-ui, -apple-system, sans-serif;
    color: {INK};
}}

/* metric "cards" */
[data-testid="stMetric"] {{
    background: #FFFFFF;
    border: 1px solid {LINE};
    border-radius: 12px;
    padding: 14px 16px;
    box-shadow: 0 1px 2px rgba(16,24,40,.05);
}}
[data-testid="stMetricValue"] {{color: {NAVY}; font-weight: 700;}}
[data-testid="stMetricLabel"] p {{color: {MUTED}; font-weight: 600; font-size: .82rem;}}

/* sidebar */
[data-testid="stSidebar"] {{background: #FBFBFC; border-right: 1px solid {LINE};}}
.wm-bar {{
    background: {NAVY}; color: #FFFFFF; font-size: .76rem; font-weight: 600;
    text-align: center; padding: 11px 8px; border-radius: 10px;
    border-top: 3px solid {AMBER}; line-height: 1.35; letter-spacing: .2px;
}}
.wm-foot {{color: {MUTED}; font-size: .72rem; text-align: center;}}

/* section header with accent bar */
.sec {{border-left: 4px solid {AMBER}; padding: 1px 0 1px 12px; margin: 4px 0 14px;}}
.sec h2 {{font-size: 1.45rem; font-weight: 700; color: {NAVY}; margin: 0; padding: 0;}}
.sec p {{color: {MUTED}; font-size: .9rem; margin: 2px 0 0;}}

/* insight caption under charts */
.insight {{
    color: {MUTED}; font-size: .84rem; border-left: 2px solid {LINE};
    padding-left: 10px; margin: -4px 0 4px;
}}

/* buttons */
.stButton > button, .stFormSubmitButton > button {{border-radius: 8px; font-weight: 600;}}
.stButton > button {{border: 1px solid {LINE};}}

/* result banner (prediction) */
.result {{border-radius: 12px; padding: 16px 18px; color: #FFFFFF; font-weight: 600;}}
.result .big {{font-size: 1.25rem; font-weight: 700;}}
.result.hi {{background: {GREEN};}}
.result.lo {{background: {SLATE};}}

/* dataframe + tables a touch cleaner */
[data-testid="stTable"] td, [data-testid="stTable"] th {{font-size: .9rem;}}
</style>
"""


def inject_css() -> None:
    """Inject the global stylesheet. Call once, right after set_page_config."""
    st.markdown(_CSS, unsafe_allow_html=True)


def section(title: str, subtitle: str | None = None) -> None:
    """Render a styled section header with an amber accent bar."""
    sub = f"<p>{subtitle}</p>" if subtitle else ""
    st.markdown(f"<div class='sec'><h2>{title}</h2>{sub}</div>", unsafe_allow_html=True)


def insight(text: str) -> None:
    """Render a subtle one-line insight under a chart (supports <b> tags)."""
    st.markdown(f"<div class='insight'>{text}</div>", unsafe_allow_html=True)


def watermark_bar(text: str) -> None:
    """Render the sidebar watermark bar."""
    st.markdown(f"<div class='wm-bar'>{text}</div>", unsafe_allow_html=True)


def style_fig(fig, height: int = 340):
    """Apply consistent, clean styling to a Plotly figure."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=10, r=10, t=46, b=10),
        font=dict(family="Segoe UI, Inter, sans-serif", size=12, color=INK),
        title=dict(font=dict(size=15, color=NAVY)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
        colorway=[AMBER, SLATE, GREEN, RED],
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor=LINE)
    return fig
