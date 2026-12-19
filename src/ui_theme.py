# src/ui_theme.py
"""
Editorial Monochrome UI Theme (Anti-AI-Slop).
Prinsip desain:
- Tanpa warna stabilo / pastel highlighter di belakang teks.
- Tipografi tegas (IBM Plex Sans + IBM Plex Mono), garis tepi tipis (1px hairline),
  kontras hitam-putih bersih, tanpa gradien dan tanpa bayangan dekoratif.
"""
from __future__ import annotations

import html
import streamlit as st

# Palet grafik monokrom arsitektural (tanpa warna neon/stabilo)
PLOTLY_PALETTE = [
    "#18181B",
    "#52525B",
    "#71717A",
    "#A1A1AA",
    "#27272A",
    "#3F3F46",
]

PLOTLY_LAYOUT = dict(
    plot_bgcolor="#FFFFFF",
    paper_bgcolor="#FFFFFF",
    font_family="IBM Plex Sans, -apple-system, sans-serif",
    font_color="#111111",
    margin=dict(l=36, r=20, t=42, b=36),
    colorway=PLOTLY_PALETTE,
    xaxis=dict(showgrid=False, linecolor="#D4D4D8", tickfont=dict(size=11, color="#27272A")),
    yaxis=dict(showgrid=True, gridcolor="#F4F4F5", linecolor="#D4D4D8", tickfont=dict(size=11, color="#27272A")),
)


def inject_css() -> None:
    """Inject monochrome anti-AI-slop CSS into Streamlit."""
    st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');

:root {
    --ink: #111111;
    --ink-muted: #52525B;
    --surface: #FFFFFF;
    --surface-subtle: #FAFAFA;
    --border: #E4E4E7;
    --border-strong: #18181B;
}

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    color: var(--ink);
}

.stApp {
    background-color: var(--surface);
}

/* Sidebar bersih monokrom */
section[data-testid="stSidebar"] {
    background-color: var(--surface-subtle);
    border-right: 1px solid var(--border);
}

/* Heading tegas dan rapat */
h1, h2, h3, h4 {
    color: var(--ink) !important;
    letter-spacing: -0.02em;
    font-weight: 600 !important;
}

/* Hilangkan warna stabilo pada inline code */
code {
    background-color: #F4F4F5 !important;
    color: #18181B !important;
    border: 1px solid #E4E4E7 !important;
    border-radius: 3px !important;
    padding: 1px 5px !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.84em !important;
}

/* Override st.success / st.info / st.warning / st.error agar TIDAK stabilo */
div[data-testid="stAlert"] {
    background-color: #FFFFFF !important;
    color: #111111 !important;
    border: 1px solid #D4D4D8 !important;
    border-left: 3px solid #18181B !important;
    border-radius: 4px !important;
    box-shadow: none !important;
}
div[data-testid="stAlert"] p {
    color: #18181B !important;
}

/* Tombol monokrom tegas */
button[kind="primary"] {
    background-color: #18181B !important;
    color: #FFFFFF !important;
    border: 1px solid #18181B !important;
    border-radius: 4px !important;
    font-weight: 500 !important;
    box-shadow: none !important;
}
button[kind="primary"]:hover {
    background-color: #27272A !important;
    border-color: #27272A !important;
}
button[kind="secondary"] {
    background-color: #FFFFFF !important;
    color: #18181B !important;
    border: 1px solid #D4D4D8 !important;
    border-radius: 4px !important;
    font-weight: 500 !important;
    box-shadow: none !important;
}
button[kind="secondary"]:hover {
    border-color: #18181B !important;
    background-color: #FAFAFA !important;
}
button:disabled {
    background-color: #F4F4F5 !important;
    color: #A1A1AA !important;
    border: 1px dashed #D4D4D8 !important;
    opacity: 1 !important;
}

/* Tab underline monokrom */
button[data-baseweb="tab"] {
    color: #52525B !important;
    font-weight: 500 !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #111111 !important;
    font-weight: 600 !important;
}
div[data-baseweb="tab-highlight"] {
    background-color: #18181B !important;
}

/* Progress bar monokrom */
div[data-testid="stProgressBar"] > div > div > div {
    background-color: #18181B !important;
}

/* Input & textarea hairline */
textarea, input[type="text"], input[type="number"] {
    border-radius: 4px !important;
}

/* Card arsitektural bersih */
.bda-card {
    background: #FFFFFF;
    border: 1px solid #D4D4D8;
    border-radius: 4px;
    padding: 16px 18px;
    margin-bottom: 12px;
}

.bda-card-strong {
    background: #FFFFFF;
    border: 1.5px solid #18181B;
    border-radius: 4px;
    padding: 18px 20px;
    margin-bottom: 12px;
}

.bda-card-title {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #52525B;
    margin-bottom: 4px;
}

.bda-card-value {
    font-size: 1.6rem;
    font-weight: 700;
    color: #111111;
    font-family: 'IBM Plex Mono', monospace;
    line-height: 1.2;
}

.bda-card-sub {
    font-size: 0.8rem;
    color: #52525B;
    margin-top: 6px;
    line-height: 1.45;
}

/* Tag / Badge: latar belakang PUTIH bersih (TANPA stabilo), hanya garis tipis + titik indikator kecil */
.bda-tag {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #FFFFFF;
    color: #18181B;
    border: 1px solid #D4D4D8;
    border-radius: 3px;
    padding: 2px 8px;
    font-size: 0.74rem;
    font-weight: 500;
    font-family: 'IBM Plex Mono', monospace;
    margin: 2px 4px 2px 0;
}

.bda-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    display: inline-block;
    flex-shrink: 0;
}
.bda-dot-red   { background: #991B1B; }
.bda-dot-amber { background: #92400E; }
.bda-dot-green { background: #166534; }
.bda-dot-navy  { background: #18181B; }

/* Lock banner bersih tanpa background kuning/merah */
.bda-lock-box {
    background: #FFFFFF;
    border: 1px dashed #71717A;
    border-radius: 4px;
    padding: 16px 20px;
    color: #27272A;
    font-size: 0.88rem;
    margin: 8px 0 14px 0;
}

/* Sidebar nav header */
.sidebar-header {
    font-size: 0.66rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #71717A;
    padding: 6px 0 4px 0;
}

/* Divider tipis */
.bda-divider {
    border: none;
    border-top: 1px solid #E4E4E7;
    margin: 18px 0;
}

/* Citation card monokrom */
.citation-card {
    background: #FFFFFF;
    border: 1px solid #E4E4E7;
    border-left: 2.5px solid #18181B;
    border-radius: 3px;
    padding: 12px 14px;
    margin-bottom: 8px;
    font-size: 0.82rem;
    overflow-wrap: anywhere;
}

.citation-score {
    font-family: 'IBM Plex Mono', monospace;
    color: #18181B;
    font-weight: 600;
}

/* Hide menu & footer without hiding the sidebar toggle button */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
.stDeployButton {display: none;}
header[data-testid="stHeader"] {background: transparent;}
</style>
""", unsafe_allow_html=True)


apply_theme = inject_css


def kpi_card(title: str, value: str, sub: str = "", strong: bool = False) -> str:
    """Return minimalist monochrome HTML KPI card."""
    safe_title = html.escape(str(title))
    safe_value = html.escape(str(value))
    sub_html = f'<div class="bda-card-sub">{html.escape(str(sub))}</div>' if sub else ""
    cls = "bda-card-strong" if strong else "bda-card"
    return f"""
<div class="{cls}">
  <div class="bda-card-title">{safe_title}</div>
  <div class="bda-card-value">{safe_value}</div>
  {sub_html}
</div>
"""


def badge(text: str, color: str = "navy") -> str:
    """Return clean bordered tag with white background (NO highlighter/stabilo fill)."""
    safe_color = color if color in {"green", "amber", "red", "navy"} else "navy"
    return (
        f'<span class="bda-tag">'
        f'<span class="bda-dot bda-dot-{safe_color}"></span>'
        f'{html.escape(str(text))}'
        f'</span>'
    )


def lock_notice(title: str, message: str) -> str:
    """Return monochrome dashed lock notice."""
    return (
        f'<div class="bda-lock-box">'
        f'<div style="font-weight:600; color:#111111; margin-bottom:4px;">{html.escape(title)}</div>'
        f'<div>{html.escape(message)}</div>'
        f'</div>'
    )


def citation_card(
    rank: int,
    text: str,
    source: str,
    score: float,
    member: str = "",
    modality: str = "",
) -> str:
    """Return monochrome HTML card for a FAISS citation chunk."""
    meta_parts = []
    if member:
        meta_parts.append(f"Anggota: {html.escape(str(member))}")
    if modality:
        meta_parts.append(f"Modalitas: {html.escape(str(modality))}")
    if source:
        meta_parts.append(f"Sumber: {html.escape(str(source))}")
    meta = " · ".join(meta_parts)
    safe_text = html.escape(str(text))
    return f"""
<div class="citation-card">
  <div style="display:flex; justify-content:space-between; margin-bottom:6px;">
    <span style="font-weight:600; color:#111111;">[Sumber {int(rank)}]</span>
    <span class="citation-score">sim={float(score):.4f}</span>
  </div>
  <div style="color:#18181B; line-height:1.5;">{safe_text}</div>
  <div style="margin-top:6px; color:#71717A; font-size:0.74rem;">{meta}</div>
</div>
"""