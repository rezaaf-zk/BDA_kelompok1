"""
Anti-AI-Slop UI Theme & Component Helpers — BDA Kelompok 1.
Palette: Navy (#0F172A, #1E3A5F), Teal (#0F766E), Amber (#D97706), Crimson (#DC2626), Slate (#F8FAFC..#64748B).
Strict monochrome & semantic slate/teal/navy design without emojis.
"""
from __future__ import annotations

import html
from typing import Any, Dict, Iterable, List, Tuple

import streamlit as st

PALETTE: Dict[str, str] = {
    "bg_canvas": "#F8FAFC",
    "bg_surface": "#FFFFFF",
    "bg_subtle": "#F1F5F9",
    "border_hairline": "#E2E8F0",
    "border_strong": "#CBD5E1",
    "text_primary": "#0F172A",
    "text_body": "#334155",
    "text_muted": "#64748B",
    "navy_900": "#0F172A",
    "navy_800": "#1E3A5F",
    "teal_700": "#0F766E",
    "teal_800": "#115E59",
    "teal_tint": "#F0FDFA",
    "teal_border": "#99F6E4",
    "amber_600": "#D97706",
    "amber_tint": "#FFFBEB",
    "amber_border": "#FDE68A",
    "crimson_600": "#DC2626",
    "crimson_tint": "#FEF2F2",
    "crimson_border": "#FECACA",
}

_TONE_STYLES: Dict[str, Tuple[str, str, str]] = {
    "teal": (PALETTE["teal_tint"], PALETTE["teal_700"], PALETTE["teal_800"]),
    "navy": (PALETTE["bg_subtle"], PALETTE["navy_800"], PALETTE["navy_900"]),
    "amber": (PALETTE["amber_tint"], PALETTE["amber_600"], "#92400E"),
    "crimson": (PALETTE["crimson_tint"], PALETTE["crimson_600"], "#991B1B"),
}

ICONS: Dict[str, str] = {
    "shield": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>'
    ),
    "layers": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/>'
        '<polyline points="2 12 12 17 22 12"/></svg>'
    ),
    "arrow_right": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<line x1="5" y1="12" x2="19" y2="12"/><polyline points="12 5 19 12 12 19"/></svg>'
    ),
    "check": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<polyline points="20 6 9 17 4 12"/></svg>'
    ),
    "lock": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<rect x="3" y="11" width="18" height="11" rx="2" ry="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/></svg>'
    ),
    "database": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/>'
        '<path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/></svg>'
    ),
    "message": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>'
    ),
    "alert": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>'
        '<line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
    ),
    "file_code": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
        '<polyline points="14 2 14 8 20 8"/><polyline points="10 13 8 15 10 17"/><polyline points="14 13 16 15 14 17"/></svg>'
    ),
    "bar_chart": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<line x1="12" y1="20" x2="12" y2="10"/><line x1="18" y1="20" x2="18" y2="4"/>'
        '<line x1="6" y1="20" x2="6" y2="16"/></svg>'
    ),
}


def inject_anti_slop_theme() -> None:
    """Inject disciplined typography, tabular figures, 8-pt spacing, and Navy/Teal tokens."""
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
    --bg-canvas: #F8FAFC;
    --bg-surface: #FFFFFF;
    --bg-subtle: #F1F5F9;
    --border-hairline: #E2E8F0;
    --border-strong: #CBD5E1;
    --text-primary: #0F172A;
    --text-body: #334155;
    --text-muted: #64748B;
    --navy-900: #0F172A;
    --navy-800: #1E3A5F;
    --teal-700: #0F766E;
    --teal-800: #115E59;
    --amber-600: #D97706;
    --crimson-600: #DC2626;
    --font-sans: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
    --radius-outer: 10px;
    --radius-inner: 6px;
}

html, body, [class*="css"] {
    font-family: var(--font-sans);
    color: var(--text-primary);
}

.stApp {
    background-color: var(--bg-canvas);
}

.block-container {
    max-width: 1180px;
    padding: 1.5rem 2rem 3rem 2rem;
}

/* Sidebar shell */
section[data-testid="stSidebar"] {
    background-color: var(--bg-surface);
    border-right: 1px solid var(--border-hairline);
}

section[data-testid="stSidebar"] .block-container {
    padding: 1.25rem 1rem 2rem 1rem;
}

/* Sidebar brand & progress */
.as-brand {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    padding-bottom: 12px;
    border-bottom: 1px solid var(--border-hairline);
    margin-bottom: 12px;
}

.as-brand-mark {
    width: 32px;
    height: 32px;
    border-radius: 6px;
    background: var(--navy-900);
    color: #FFFFFF;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.as-brand-title {
    font-size: 0.98rem;
    font-weight: 700;
    line-height: 1.25;
    color: var(--text-primary);
    letter-spacing: -0.015em;
}

.as-brand-sub {
    font-size: 0.78rem;
    color: var(--text-muted);
    margin-top: 2px;
}

.as-progress-wrap {
    margin-bottom: 14px;
}

.as-progress-meta {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.78rem;
    font-weight: 500;
    color: var(--text-body);
    margin-bottom: 6px;
    font-variant-numeric: tabular-nums;
}

.as-progress-track {
    width: 100%;
    height: 4px;
    background: var(--border-hairline);
    border-radius: 2px;
    overflow: hidden;
}

.as-progress-fill {
    height: 100%;
    background: var(--teal-700);
    border-radius: 2px;
    transition: width 180ms cubic-bezier(0.23, 1, 0.32, 1);
}

/* Buttons: 8-state tactile feedback */
.stButton > button,
.stDownloadButton > button {
    border-radius: var(--radius-inner);
    font-family: var(--font-sans);
    font-weight: 500;
    font-size: 0.875rem;
    min-height: 38px;
    transition: background-color 140ms cubic-bezier(0.23, 1, 0.32, 1),
                border-color 140ms cubic-bezier(0.23, 1, 0.32, 1),
                color 140ms cubic-bezier(0.23, 1, 0.32, 1),
                transform 80ms cubic-bezier(0.23, 1, 0.32, 1);
}

.stButton > button[kind="primary"] {
    background-color: var(--teal-700);
    border: 1px solid var(--teal-700);
    color: #FFFFFF;
}

.stButton > button[kind="primary"]:hover:not(:disabled) {
    background-color: var(--teal-800);
    border-color: var(--teal-800);
}

.stButton > button[kind="secondary"],
.stDownloadButton > button {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-strong);
    color: var(--text-primary);
}

.stButton > button[kind="secondary"]:hover:not(:disabled),
.stDownloadButton > button:hover:not(:disabled) {
    background-color: var(--bg-subtle);
    border-color: var(--navy-800);
}

.stButton > button:focus-visible,
.stDownloadButton > button:focus-visible {
    outline: 2px solid var(--teal-700);
    outline-offset: 2px;
}

.stButton > button:active:not(:disabled),
.stDownloadButton > button:active:not(:disabled) {
    transform: scale(0.985);
}

.stButton > button:disabled {
    opacity: 0.48;
    cursor: not-allowed;
}

/* Sidebar stepper buttons */
section[data-testid="stSidebar"] .stButton > button {
    justify-content: flex-start;
    text-align: left;
    padding: 0.45rem 0.7rem;
    font-size: 0.82rem;
    min-height: 36px;
    font-variant-numeric: tabular-nums;
}

section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background-color: var(--navy-900);
    border-color: var(--navy-900);
    color: #FFFFFF;
}

section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover:not(:disabled) {
    background-color: var(--navy-800);
    border-color: var(--navy-800);
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 20px;
    border-bottom: 1px solid var(--border-hairline);
    padding-bottom: 0;
}

.stTabs [data-baseweb="tab"] {
    font-family: var(--font-sans);
    font-size: 0.9rem;
    font-weight: 500;
    color: var(--text-muted);
    padding: 0.6rem 0.25rem;
    border-bottom: 2px solid transparent;
    background: transparent;
}

.stTabs [aria-selected="true"] {
    color: var(--text-primary);
    font-weight: 600;
    border-bottom-color: var(--teal-700);
}

/* Stage Header Card */
.as-stage-header {
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-left: 4px solid var(--navy-800);
    border-radius: var(--radius-outer);
    padding: 16px 20px;
    margin-bottom: 16px;
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 16px;
}

.as-stage-header--done {
    border-left-color: var(--teal-700);
}

.as-stage-meta {
    font-size: 0.8125rem;
    font-weight: 500;
    color: var(--text-muted);
    font-variant-numeric: tabular-nums;
    margin-bottom: 4px;
}

.as-stage-title {
    margin: 0;
    font-size: 1.35rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.25;
    color: var(--text-primary);
}

.as-stage-sub {
    margin-top: 4px;
    font-size: 0.875rem;
    color: var(--text-body);
    max-width: 72ch;
    line-height: 1.5;
}

.as-stage-badge {
    font-family: var(--font-mono);
    font-size: 0.75rem;
    font-weight: 500;
    padding: 4px 10px;
    border-radius: var(--radius-inner);
    border: 1px solid var(--border-hairline);
    background: var(--bg-subtle);
    color: var(--text-body);
    white-space: nowrap;
}

.as-stage-badge--done {
    background: #F0FDFA;
    border-color: #99F6E4;
    color: #115E59;
}

/* Handoff Banner */
.as-handoff {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    padding: 12px 16px;
    border-radius: var(--radius-outer);
    border: 1px solid var(--border-hairline);
    border-left-width: 3px;
    margin-bottom: 16px;
    font-size: 0.875rem;
    line-height: 1.55;
}

.as-handoff-icon {
    margin-top: 2px;
    flex-shrink: 0;
    display: inline-flex;
}

.as-handoff-body {
    max-width: 75ch;
}

/* KPI Strip */
.as-kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 12px;
    margin: 12px 0 20px 0;
}

.as-kpi-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-top: 3px solid var(--navy-800);
    border-radius: var(--radius-outer);
    padding: 14px 16px;
}

.as-kpi-label {
    font-size: 0.78rem;
    font-weight: 500;
    color: var(--text-muted);
    margin-bottom: 6px;
}

.as-kpi-value {
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 1.25rem;
    font-weight: 600;
    color: var(--text-primary);
    line-height: 1.25;
}

.as-kpi-sub {
    font-size: 0.78rem;
    color: var(--text-body);
    margin-top: 4px;
}

/* Status Strip */
.as-status-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 12px 20px;
    align-items: center;
    padding: 10px 14px;
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: var(--radius-outer);
    margin-bottom: 16px;
    font-size: 0.8125rem;
}

.as-status-item {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    color: var(--text-body);
    font-variant-numeric: tabular-nums;
}

.as-status-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
}

/* Empty State */
.as-empty {
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: var(--radius-outer);
    padding: 28px 24px;
    margin-top: 8px;
}

.as-empty-head {
    display: flex;
    align-items: center;
    gap: 10px;
    color: var(--navy-800);
    font-weight: 600;
    font-size: 1rem;
    margin-bottom: 8px;
}

.as-empty-desc {
    color: var(--text-body);
    font-size: 0.875rem;
    line-height: 1.6;
    max-width: 72ch;
    margin-bottom: 10px;
}

.as-empty-code {
    font-family: var(--font-mono);
    font-size: 0.8rem;
    background: var(--bg-subtle);
    border: 1px solid var(--border-hairline);
    border-radius: var(--radius-inner);
    padding: 8px 12px;
    color: var(--text-primary);
    display: inline-block;
}

/* Inputs, Code Areas, Tables */
.stTextArea textarea,
.stTextInput input,
.stNumberInput input {
    font-family: var(--font-mono);
    font-size: 0.85rem;
    border-radius: var(--radius-inner);
    border-color: var(--border-strong);
}

.stTextArea textarea:focus,
.stTextInput input:focus,
.stNumberInput input:focus {
    border-color: var(--teal-700);
    box-shadow: 0 0 0 1px var(--teal-700);
}

div[data-testid="stDataFrame"] {
    border: 1px solid var(--border-hairline);
    border-radius: var(--radius-outer);
    overflow: hidden;
    font-variant-numeric: tabular-nums;
}

@media (prefers-reduced-motion: reduce) {
    .stButton > button,
    .stDownloadButton > button,
    .as-progress-fill {
        transition: none;
    }
    .stButton > button:active:not(:disabled),
    .stDownloadButton > button:active:not(:disabled) {
        transform: none;
    }
}
</style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_header(done_count: int, total_steps: int) -> None:
    pct = int(round((done_count / max(total_steps, 1)) * 100))
    st.markdown(
        f"""
<div class="as-brand">
  <div class="as-brand-mark">{ICONS["shield"]}</div>
  <div>
    <div class="as-brand-title">Audit Terpadu 9 Model</div>
    <div class="as-brand-sub">Kelompok 1 · Reza · Fahmud · Rafli</div>
  </div>
</div>
<div class="as-progress-wrap">
  <div class="as-progress-meta">
    <span>Progres alur berantai</span>
    <span>{done_count} / {total_steps} tahap</span>
  </div>
  <div class="as-progress-track">
    <div class="as-progress-fill" style="width:{pct}%;"></div>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )


def render_stage_header(
    step: int,
    total_steps: int,
    title: str,
    subtitle: str,
    pillar: str,
    is_done: bool = False,
) -> None:
    done_cls = " as-stage-header--done" if is_done else ""
    badge_cls = " as-stage-badge--done" if is_done else ""
    badge_txt = "Selesai" if is_done else "Aktif"
    st.markdown(
        f"""
<div class="as-stage-header{done_cls}">
  <div>
    <div class="as-stage-meta">Tahap {step:02d} dari {total_steps} · Pilar {html.escape(pillar)}</div>
    <h2 class="as-stage-title">{html.escape(title)}</h2>
    <div class="as-stage-sub">{html.escape(subtitle)}</div>
  </div>
  <div class="as-stage-badge{badge_cls}">{badge_txt}</div>
</div>
        """,
        unsafe_allow_html=True,
    )


def render_handoff_banner(label: str, message: str, tone: str = "teal") -> None:
    bg, accent, text_col = _TONE_STYLES.get(tone, _TONE_STYLES["teal"])
    st.markdown(
        f"""
<div class="as-handoff" style="background:{bg};border-left-color:{accent};color:{text_col};">
  <span class="as-handoff-icon" style="color:{accent};">{ICONS["arrow_right"]}</span>
  <div class="as-handoff-body"><strong>{html.escape(label)}:</strong> {html.escape(message)}</div>
</div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_strip(items: List[Dict[str, Any]]) -> None:
    cards: List[str] = []
    for item in items:
        tone = str(item.get("tone", "navy"))
        _, accent, _ = _TONE_STYLES.get(tone, _TONE_STYLES["navy"])
        label = html.escape(str(item.get("label", "")))
        value = html.escape(str(item.get("value", "-")))
        sub = str(item.get("sublabel", "")).strip()
        sub_html = f'<div class="as-kpi-sub">{html.escape(sub)}</div>' if sub else ""
        cards.append(
            f'<div class="as-kpi-card" style="border-top-color:{accent};">'
            f'<div class="as-kpi-label">{label}</div>'
            f'<div class="as-kpi-value">{value}</div>'
            f'{sub_html}</div>'
        )
    st.markdown(f'<div class="as-kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_status_bar(items: Iterable[Tuple[str, str, str]]) -> None:
    """Render inline telemetry items: (label, status_text, tone)."""
    parts: List[str] = []
    for label, status_text, tone in items:
        _, dot_color, _ = _TONE_STYLES.get(tone, _TONE_STYLES["navy"])
        parts.append(
            f'<span class="as-status-item">'
            f'<span class="as-status-dot" style="background:{dot_color};"></span>'
            f'<span><strong>{html.escape(label)}:</strong> {html.escape(status_text)}</span>'
            f'</span>'
        )
    st.markdown(f'<div class="as-status-strip">{"".join(parts)}</div>', unsafe_allow_html=True)


def render_empty_state(title: str, description: str, action_hint: str) -> None:
    st.markdown(
        f"""
<div class="as-empty">
  <div class="as-empty-head">{ICONS["database"]}<span>{html.escape(title)}</span></div>
  <div class="as-empty-desc">{html.escape(description)}</div>
  <div class="as-empty-code">{html.escape(action_hint)}</div>
</div>
        """,
        unsafe_allow_html=True,
    )


def style_matplotlib_axis(ax: Any, title: str, xlabel: str = "", ylabel: str = "") -> None:
    """Apply clean Anti-Slop styling to a Matplotlib Axes object."""
    ax.set_facecolor(PALETTE["bg_surface"])
    ax.figure.set_facecolor(PALETTE["bg_surface"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PALETTE["border_strong"])
    ax.spines["bottom"].set_color(PALETTE["border_strong"])
    ax.grid(axis="x", linestyle="--", linewidth=0.75, color=PALETTE["border_hairline"], alpha=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(colors=PALETTE["text_body"], labelsize=9)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=PALETTE["text_primary"], pad=12)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9, color=PALETTE["text_muted"], labelpad=8)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color=PALETTE["text_muted"], labelpad=8)
