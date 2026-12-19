# src/ui_theme.py
"""Shared CSS injection and UI component helpers (Kelompok 1 BDA)."""
from __future__ import annotations

import html
import streamlit as st

PLOTLY_PALETTE = [
    "#1E3A5F", "#0F766E", "#334155", "#B45309",
    "#0EA5E9", "#64748B", "#0369A1", "#DC2626",
]

PLOTLY_LAYOUT = dict(
    plot_bgcolor="#FFFFFF",
    paper_bgcolor="#FFFFFF",
    font_family="IBM Plex Sans, sans-serif",
    font_color="#0F172A",
    margin=dict(l=40, r=20, t=40, b=40),
    colorway=PLOTLY_PALETTE,
)


def inject_css() -> None:
    """Inject global CSS into the Streamlit page."""
    st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    color: #0F172A;
}

.stApp {
    background-color: #F8FAFC;
}

/* Card component */
.bda-card {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 8px;
    padding: 20px 24px;
    margin-bottom: 12px;
}

.bda-card-title {
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #475569;
    margin-bottom: 4px;
}

.bda-card-value {
    font-size: 1.75rem;
    font-weight: 700;
    color: #1E3A5F;
    font-family: 'IBM Plex Mono', monospace;
}

.bda-card-sub {
    font-size: 0.8rem;
    color: #64748B;
    margin-top: 4px;
}

/* Status badges */
.badge-green {
    display: inline-block;
    background: #DCFCE7;
    color: #15803D;
    border: 1px solid #86EFAC;
    border-radius: 4px;
    padding: 2px 10px;
    font-size: 0.75rem;
    font-weight: 600;
}

.badge-amber {
    display: inline-block;
    background: #FEF3C7;
    color: #B45309;
    border: 1px solid #FCD34D;
    border-radius: 4px;
    padding: 2px 10px;
    font-size: 0.75rem;
    font-weight: 600;
}

.badge-red {
    display: inline-block;
    background: #FEE2E2;
    color: #B91C1C;
    border: 1px solid #FCA5A5;
    border-radius: 4px;
    padding: 2px 10px;
    font-size: 0.75rem;
    font-weight: 600;
}

.badge-navy {
    display: inline-block;
    background: #EFF6FF;
    color: #1E3A5F;
    border: 1px solid #93C5FD;
    border-radius: 4px;
    padding: 2px 10px;
    font-size: 0.75rem;
    font-weight: 600;
}

/* Code / mono text */
.mono {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.85rem;
}

/* Sidebar nav header */
.sidebar-header {
    font-size: 0.65rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #94A3B8;
    padding: 8px 0 4px 0;
}

/* Divider */
.bda-divider {
    border: none;
    border-top: 1px solid #E2E8F0;
    margin: 16px 0;
}

/* Citation card */
.citation-card {
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-left: 4px solid #1E3A5F;
    border-radius: 4px;
    padding: 12px 16px;
    margin-bottom: 8px;
    font-size: 0.82rem;
    overflow-wrap: anywhere;
}

.citation-score {
    font-family: 'IBM Plex Mono', monospace;
    color: #1E3A5F;
    font-weight: 600;
}

/* Hide menu & footer without hiding the sidebar toggle button in header */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
.stDeployButton {display: none;}
header[data-testid="stHeader"] {background: transparent;}
</style>
""", unsafe_allow_html=True)


# Compatibility alias
apply_theme = inject_css


def kpi_card(title: str, value: str, sub: str = "") -> str:
    """Return HTML for a KPI card."""
    safe_title = html.escape(str(title))
    safe_value = html.escape(str(value))
    sub_html = f'<div class="bda-card-sub">{html.escape(str(sub))}</div>' if sub else ""
    return f"""
<div class="bda-card">
  <div class="bda-card-title">{safe_title}</div>
  <div class="bda-card-value">{safe_value}</div>
  {sub_html}
</div>
"""


def badge(text: str, color: str = "navy") -> str:
    """Return HTML badge. color: green | amber | red | navy"""
    safe_color = color if color in {"green", "amber", "red", "navy"} else "navy"
    return f'<span class="badge-{safe_color}">{html.escape(str(text))}</span>'


def citation_card(
    rank: int,
    text: str,
    source: str,
    score: float,
    member: str = "",
    modality: str = "",
) -> str:
    """Return HTML for a FAISS citation card (HTML-escaped to prevent broken layout on C++/HTML chunks)."""
    meta_parts = []
    if member:
        meta_parts.append(f"Member: {html.escape(str(member))}")
    if modality:
        meta_parts.append(f"Modality: {html.escape(str(modality))}")
    if source:
        meta_parts.append(f"Source: {html.escape(str(source))}")
    meta = " | ".join(meta_parts)
    safe_text = html.escape(str(text))
    return f"""
<div class="citation-card">
  <div style="display:flex; justify-content:space-between; margin-bottom:6px;">
    <span style="font-weight:600; color:#1E3A5F;">[Sumber {int(rank)}]</span>
    <span class="citation-score">sim={float(score):.4f}</span>
  </div>
  <div style="color:#0F172A; line-height:1.5;">{safe_text}</div>
  <div style="margin-top:6px; color:#64748B; font-size:0.75rem;">{meta}</div>
</div>
"""