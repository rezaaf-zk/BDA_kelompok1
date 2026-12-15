"""
app.py
Kelompok 1 — Sistem Audit Perangkat Lunak & Web Terpadu (9 Model Berantai + Unified RAG)
Dilengkapi:
1. Autentikasi Login/Logout (src/auth.py)
2. Perbaikan UI Anti-Crop untuk Streamlit Community Cloud (top tab bar & sidebar 10 tahap)
3. Sequential Gated Pipeline 9 Model + Tahap 10 Penggabungan Akhir & Unified RAG
"""
from __future__ import annotations
import io
import json
from datetime import datetime
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import streamlit as st

from src.auth import logout_button, require_login
from src.inference_engine import (
    bytes_to_malevis_rgb,
    infer_stage1_vdisc,
    infer_stage2_malevis,
    infer_stage3_unified_bug,
    infer_stage4_technical_debt,
    infer_stage5_ticket_tagger,
    infer_stage6_rafli_text,
    infer_stage7_arxiv,
    infer_stage8_webscreenshots,
    infer_stage9_websrc,
)
from src.pyspark_engine import load_unified_analytics
from src.rag_engine import (
    answer_rag_query,
    get_gemini_status,
    load_rag_resources,
    synthesize_9_stage_audit,
)

# ==============================================================================
# 1. KONFIGURASI HALAMAN & GERBANG AUTENTIKASI
# ==============================================================================
st.set_page_config(
    page_title="Kelompok 1 — Audit Terpadu 9 Model & RAG",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

require_login()

# ==============================================================================
# 2. CSS ANTI-CROP & TEMA PROFESIONAL (NAVY / TEAL / SLATE — TANPA UNGU)
# ==============================================================================
st.markdown("""
<style>
    /* Cegah tab atas terpotong oleh toolbar/header Streamlit Community Cloud */
    .main .block-container,
    section.main > div.block-container,
    [data-testid="stAppViewContainer"] .block-container {
        padding-top: 3.85rem !important;
        padding-bottom: 3rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
    }

    /* Pastikan deretan tab atas tampil utuh dan aman di layar sempit */
    .stTabs [data-baseweb="tab-list"] {
        gap: 1.5rem;
        padding-top: 0.3rem;
        overflow-x: auto;
        overflow-y: visible;
        border-bottom: 1px solid #E2E8F0;
    }
    .stTabs [data-baseweb="tab"] {
        height: auto !important;
        padding-top: 0.55rem !important;
        padding-bottom: 0.55rem !important;
        white-space: nowrap;
        color: #475569;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        color: #0F766E !important;
        font-weight: 600 !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        background-color: #0F766E !important;
    }

    /* Sidebar rapi agar 10 tahap + Reset + Logout tidak terpotong */
    section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
        padding-top: 1.15rem !important;
        padding-bottom: 2.5rem !important;
    }
    section[data-testid="stSidebar"] .stButton > button {
        padding-top: 0.34rem !important;
        padding-bottom: 0.34rem !important;
        font-size: 0.85rem !important;
        border-radius: 8px !important;
    }

    /* Tombol primary berwarna Teal */
    .stButton > button[kind="primary"] {
        background-color: #0F766E !important;
        border-color: #0F766E !important;
        color: #FFFFFF !important;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #115E59 !important;
        border-color: #115E59 !important;
    }

    /* Kartu header tiap tahap */
    .stage-card {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-left: 5px solid #0F172A;
        border-radius: 10px;
        padding: 1.15rem 1.35rem;
        margin-top: 0.5rem;
        margin-bottom: 1.1rem;
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 1rem;
    }
    .stage-meta {
        font-size: 0.82rem;
        color: #475569;
        margin-bottom: 0.3rem;
    }
    .stage-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 0.35rem 0;
        line-height: 1.2;
    }
    .stage-sub {
        font-size: 0.88rem;
        color: #334155;
    }
    .stage-pill {
        background: #F1F5F9;
        border: 1px solid #CBD5E1;
        color: #0F172A;
        font-size: 0.8rem;
        font-weight: 600;
        padding: 0.28rem 0.75rem;
        border-radius: 6px;
        white-space: nowrap;
    }

    /* Kotak handoff koneksi antar tahap */
    .handoff-box {
        background: #F0FDFA;
        border: 1px solid #99F6E4;
        color: #115E59;
        padding: 0.78rem 1rem;
        border-radius: 8px;
        margin-bottom: 1rem;
        font-size: 0.9rem;
    }

    /* Bar status untuk Tab RAG */
    .rag-status-bar {
        background: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-radius: 8px;
        padding: 0.65rem 1rem;
        margin-bottom: 1rem;
        display: flex;
        flex-wrap: wrap;
        gap: 1.25rem;
        font-size: 0.85rem;
        color: #334155;
    }
    .dot-green { color: #0F766E; font-weight: 700; }
    .dot-amber { color: #D97706; font-weight: 700; }
    .dot-navy  { color: #1E3A5F; font-weight: 700; }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 3. DEFINISI 9 TAHAP BERANTAI + TAHAP 10 PENGGABUNGAN AKHIR
# ==============================================================================
TOTAL_MODEL_STEPS = 9

PIPELINE_STAGES = [
    (1,  "Audit Kerentanan Kode",         "Reza (09020624041) · Teks · Draper VDISC",              "Keamanan Kode & Biner"),
    (2,  "Deteksi Malware Biner",         "Rafli (09030624071) · Gambar · MaleVis 26 Kelas",       "Keamanan Kode & Biner"),
    (3,  "Analisis Modul Bug-Prone",      "Rafli (09030624071) · Dokumen · Unified Bug v1.2",      "Kualitas Struktur & Technical Debt"),
    (4,  "Prediksi Technical Debt",       "Fahmud (09020624038) · Dokumen · Technical Debt v2.0.1","Kualitas Struktur & Technical Debt"),
    (5,  "Triase Tiket Isu Otomatis",     "Fahmud (09020624038) · Teks · GitHub Ticket Tagger",    "Triase Isu & Pemetaan Solusi"),
    (6,  "Eskalasi & Verifikasi Isu",     "Rafli (09030624071) · Teks · Issue/Bug Classifier",     "Triase Isu & Pemetaan Solusi"),
    (7,  "Pemetaan Domain Riset Solusi",  "Reza (09020624041) · Dokumen · arXiv 11 Kelas",         "Triase Isu & Pemetaan Solusi"),
    (8,  "Klasifikasi Domain Visual Web", "Reza (09020624041) · Gambar · WebScreenshots",          "Integritas Web & Antarmuka"),
    (9,  "Verifikasi QA DOM Multimodal",  "Fahmud (09020624038) · Multimodal · WebSRC",            "Integritas Web & Antarmuka"),
    (10, "Penggabungan Akhir & RAG",      "Kelompok 1 · Unified Synthesis 9 Model + FAISS",        "Sintesis Terpadu"),
]

# ==============================================================================
# 4. SAMPEL UJI CEPAT
# ==============================================================================
SAMPLE_C_CODE = """void copy_user_payload(char *user_input) {
    char buffer[64];
    strcpy(buffer, user_input);
    sprintf(buffer, "Payload: %s", user_input);
    printf("%s\\n", buffer);
}"""

SAMPLE_HTML = """<html>
<head><title>Portal Layanan Wisata & Tiket</title></head>
<body>
  <h1>Portal Pemesanan Tiket Wisata Nusantara</h1>
  <label>Status Sistem</label><span>Aktif - Pembayaran QRIS Tersedia</span>
  <label>Harga Paket</label><span>Rp 450.000 / orang</span>
  <button>Pesan Sekarang</button>
</body>
</html>"""


def make_sample_web_screenshot() -> bytes:
    img = Image.new("RGB", (480, 320), (245, 248, 252))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 480, 56], fill=(15, 23, 42))
    draw.rectangle([24, 76, 456, 190], fill=(15, 118, 110))
    draw.rectangle([24, 210, 220, 286], fill=(226, 232, 240))
    draw.rectangle([240, 210, 456, 286], fill=(226, 232, 240))
    draw.rectangle([340, 14, 456, 42], fill=(217, 119, 6))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ==============================================================================
# 5. MANAJEMEN SESSION STATE (GATING & HANDOFF)
# ==============================================================================
if "unlocked_step" not in st.session_state:
    st.session_state.unlocked_step = 1
if "active_step" not in st.session_state:
    st.session_state.active_step = 1
if "pipeline_results" not in st.session_state:
    st.session_state.pipeline_results = {}
if "shared_artifacts" not in st.session_state:
    st.session_state.shared_artifacts = {}
if "final_synthesis" not in st.session_state:
    st.session_state.final_synthesis = None
if "rag_chat_history" not in st.session_state:
    st.session_state.rag_chat_history = []


def complete_stage(
    step_num: int,
    stage_title: str,
    pillar: str,
    res: Dict[str, Any],
    handoff: Dict[str, Any] | None = None,
) -> None:
    st.session_state.pipeline_results[step_num] = {
        "step": step_num,
        "stage_name": stage_title,
        "pillar": pillar,
        "mode": res.get("mode", "-"),
        "prediction": str(res.get("prediction", "-")),
        "confidence": float(res.get("confidence", 0.0)),
        "risk_score": float(res.get("risk_score", 0.0)),
        "detail": str(res.get("detail", "-")),
        "raw": res,
    }
    if handoff:
        st.session_state.shared_artifacts.update(handoff)
    if st.session_state.unlocked_step <= step_num:
        st.session_state.unlocked_step = min(step_num + 1, TOTAL_MODEL_STEPS + 1)
    st.session_state.final_synthesis = None


def enforce_gate(required_step: int) -> None:
    if required_step > 1 and (required_step - 1) not in st.session_state.pipeline_results:
        st.error(f"Tahap {required_step} masih TERKUNCI. Selesaikan Tahap {required_step - 1} terlebih dahulu.")
        st.stop()


# ==============================================================================
# 6. SIDEBAR: BRAND + PROGRES + STEPPER 10 TAHAP + RESET + LOGOUT
# ==============================================================================
with st.sidebar:
    st.markdown(
        """
        <div style="display:flex; align-items:center; gap:10px; margin-bottom:10px;">
            <div style="width:36px; height:36px; border-radius:8px; background:#0F172A; color:#FFFFFF;
                        display:flex; align-items:center; justify-content:center; font-size:1.1rem;">🛡️</div>
            <div>
                <div style="font-weight:700; font-size:0.98rem; color:#0F172A; line-height:1.2;">Audit Terpadu 9 Model</div>
                <div style="font-size:0.75rem; color:#64748B;">Kelompok 1 · Reza · Fahmud · Rafli</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    done_count = len(st.session_state.pipeline_results)
    st.markdown(
        f"<div style='display:flex; justify-content:space-between; font-size:0.8rem; color:#475569; margin-bottom:2px;'>"
        f"<span>Progres alur berantai</span><span><b>{done_count} / {TOTAL_MODEL_STEPS}</b> tahap</span></div>",
        unsafe_allow_html=True,
    )
    st.progress(done_count / TOTAL_MODEL_STEPS)

    for sid, title, subtitle, _ in PIPELINE_STAGES:
        is_done   = (sid in st.session_state.pipeline_results) if sid <= 9 else (st.session_state.final_synthesis is not None)
        is_locked = sid > st.session_state.unlocked_step
        is_active = (sid == st.session_state.active_step)

        prefix = "✓ " if is_done else ""
        label  = f"{prefix}{sid:02d} {title}"
        if st.button(
            label,
            key=f"nav_stage_{sid}",
            disabled=is_locked,
            type="primary" if is_active else "secondary",
            use_container_width=True,
            help=subtitle,
        ):
            st.session_state.active_step = sid
            st.rerun()

    st.markdown("<div style='margin-top:8px;'></div>", unsafe_allow_html=True)
    if st.button("Reset Seluruh Alur Audit", use_container_width=True):
        st.session_state.unlocked_step = 1
        st.session_state.active_step = 1
        st.session_state.pipeline_results = {}
        st.session_state.shared_artifacts = {}
        st.session_state.final_synthesis = None
        st.rerun()

logout_button()

# ==============================================================================
# 7. NAVIGASI 3 TAB UTAMA
# ==============================================================================
tab_pipeline, tab_pyspark, tab_rag = st.tabs([
    "Alur Audit Berantai (Tahap 1–10)",
    "PySpark Unified Analytics (9 Dataset)",
    "Unified RAG Assistant (FAISS + Gemini)",
])

# ------------------------------------------------------------------------------
# TAB 1: SEQUENTIAL GATED PIPELINE (TAHAP 1 .. 10)
# ------------------------------------------------------------------------------
with tab_pipeline:
    step = st.session_state.active_step
    _, cur_title, cur_sub, cur_pillar = PIPELINE_STAGES[step - 1]
    status_pill = "Selesai" if step in st.session_state.pipeline_results else "Aktif"

    st.markdown(
        f"""
        <div class="stage-card">
            <div>
                <div class="stage-meta">Tahap {step:02d} dari 10 · Pilar {cur_pillar}</div>
                <div class="stage-title">{cur_title}</div>
                <div class="stage-sub">{cur_sub}</div>
            </div>
            <div class="stage-pill">{status_pill}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ===== TAHAP 1: VDISC (TEKS) =====
    if step == 1:
        c_lbl, c_btn = st.columns([4, 1])
        with c_lbl:
            st.markdown("Masukkan fungsi kode C/C++ untuk pemindaian kerentanan statis (Draper VDISC).")
        with c_btn:
            if st.button("Muat Sampel Kode", use_container_width=True):
                st.session_state["input_s1_code"] = SAMPLE_C_CODE

        code_in = st.text_area(
            "Kode Sumber C/C++",
            value=st.session_state.get("input_s1_code", SAMPLE_C_CODE),
            height=190,
            label_visibility="collapsed",
        )
        if st.button("Jalankan Tahap 1 dan Buka Tahap 2", type="primary"):
            if not code_in.strip():
                st.warning("Kode sumber tidak boleh kosong.")
            else:
                res = infer_stage1_vdisc(code_in)
                auto_byte_png = bytes_to_malevis_rgb(code_in.encode("utf-8"), size=224)
                complete_stage(
                    1, cur_title, cur_pillar, res,
                    handoff={"raw_code": code_in, "auto_byteplot_png": auto_byte_png, "vdisc_pred": res["prediction"]},
                )
                st.session_state.active_step = 2
                st.rerun()

    # ===== TAHAP 2: MALEVIS (GAMBAR) =====
    elif step == 2:
        enforce_gate(2)
        p1 = st.session_state.pipeline_results[1]
        st.markdown(
            f'<div class="handoff-box"><b>Koneksi dari Tahap 1 (VDISC):</b> Status kode = <b>{p1["prediction"]}</b> '
            f'(Confidence {p1["confidence"]:.1%}, Risk {p1["risk_score"]*100:.1f}/100). Byte kode otomatis dikonversi '
            f'ke citra RGB Byte-Plot 224×224 di bawah ini, atau unggah gambar byte-plot MaleVis (.png/.jpg).</div>',
            unsafe_allow_html=True,
        )
        src_mode = st.radio(
            "Sumber Citra Biner (26 Kelas MaleVis):",
            ["Konversi Otomatis Kode Tahap 1 (Byte-Plot RGB)", "Unggah Citra Byte-Plot MaleVis (.png/.jpg)"],
            horizontal=True,
        )
        img_bytes = None
        if src_mode.startswith("Konversi"):
            img_bytes = st.session_state.shared_artifacts.get("auto_byteplot_png")
            if img_bytes:
                st.image(img_bytes, caption="Citra RGB Byte-Plot 224×224 hasil konversi otomatis dari Tahap 1", width=230)
        else:
            up = st.file_uploader("Unggah gambar byte-plot MaleVis:", type=["png", "jpg", "jpeg"])
            if up:
                img_bytes = up.read()
                st.image(img_bytes, caption="Citra MaleVis yang diunggah", width=230)

        if st.button("Jalankan Tahap 2 dan Buka Tahap 3", type="primary"):
            if not img_bytes:
                st.warning("Unggah gambar atau pilih konversi otomatis dari Tahap 1.")
            else:
                res = infer_stage2_malevis(img_bytes, stage1_risk=p1["risk_score"])
                complete_stage(2, cur_title, cur_pillar, res, handoff={"malevis_pred": res["prediction"]})
                st.session_state.active_step = 3
                st.rerun()

    # ===== TAHAP 3: UNIFIED BUG DATASET (DOKUMEN / OO METRICS) =====
    elif step == 3:
        enforce_gate(3)
        p1, p2 = st.session_state.pipeline_results[1], st.session_state.pipeline_results[2]
        st.markdown(
            f'<div class="handoff-box"><b>Koneksi dari Tahap 1–2 (Pilar Keamanan):</b> Kode = <b>{p1["prediction"]}</b>, '
            f'Biner = <b>{p2["prediction"]}</b>. Lanjutkan audit pada metrik struktur kelas/file (Unified Bug v1.2).</div>',
            unsafe_allow_html=True,
        )
        c1, c2, c3, c4, c5 = st.columns(5)
        wmc  = c1.number_input("WMC", min_value=0.0, value=28.0)
        cbo  = c2.number_input("CBO", min_value=0.0, value=14.0)
        rfc  = c3.number_input("RFC", min_value=0.0, value=48.0)
        lloc = c4.number_input("LLOC", min_value=1.0, value=260.0)
        mccc = c5.number_input("McCC", min_value=1.0, value=12.0)

        c6, c7, c8 = st.columns(3)
        dit  = c6.number_input("DIT", min_value=0.0, value=3.0)
        noc  = c7.number_input("NOC", min_value=0.0, value=1.0)
        lcom = c8.number_input("LCOM5", min_value=0.0, value=4.0)

        oo_metrics = {"WMC": wmc, "CBO": cbo, "RFC": rfc, "LLOC": lloc, "McCC": mccc, "DIT": dit, "NOC": noc, "LCOM5": lcom}
        if st.button("Jalankan Tahap 3 dan Buka Tahap 4", type="primary"):
            res = infer_stage3_unified_bug(oo_metrics)
            complete_stage(3, cur_title, cur_pillar, res, handoff={"oo_metrics": oo_metrics, "bug_pred": res["prediction"]})
            st.session_state.active_step = 4
            st.rerun()

    # ===== TAHAP 4: TECHNICAL DEBT V2.0.1 (DOKUMEN / SONARQUBE) =====
    elif step == 4:
        enforce_gate(4)
        p3 = st.session_state.pipeline_results[3]
        st.markdown(
            f'<div class="handoff-box"><b>Koneksi dari Tahap 3 (Unified Bug):</b> Modul diprediksi <b>{p3["prediction"]}</b> '
            f'(Risk {p3["risk_score"]*100:.1f}/100). Skor diteruskan sebagai konteks prediksi Fault-Inducing Commit (TD v2.0.1).</div>',
            unsafe_allow_html=True,
        )
        c1, c2, c3 = st.columns(3)
        crit   = c1.number_input("CRITICAL_VIOLATIONS", min_value=0.0, value=4.0)
        major  = c2.number_input("MAJOR_VIOLATIONS", min_value=0.0, value=14.0)
        vuln   = c3.number_input("VULNERABILITIES (SonarQube)", min_value=0.0, value=2.0)

        c4, c5, c6 = st.columns(3)
        cog    = c4.number_input("COGNITIVE_COMPLEXITY", min_value=0.0, value=36.0)
        smells = c5.number_input("CODE_SMELLS", min_value=0.0, value=24.0)
        sqale  = c6.number_input("SQALE_INDEX (menit remedi)", min_value=0.0, value=240.0)

        sonar_in = {
            "CRITICAL_VIOLATIONS": crit, "MAJOR_VIOLATIONS": major, "VULNERABILITIES": vuln,
            "COGNITIVE_COMPLEXITY": cog, "CODE_SMELLS": smells, "SQALE_INDEX": sqale,
        }
        if st.button("Jalankan Tahap 4 dan Susun Draf Tiket Tahap 5", type="primary"):
            res = infer_stage4_technical_debt(sonar_in, stage3_risk=p3["risk_score"])
            p1, p2 = st.session_state.pipeline_results[1], st.session_state.pipeline_results[2]
            auto_issue = (
                f"[Auto-Audit Ticket] Security & Quality Alert: Code scan detected {p1['prediction']} "
                f"(buffer/memory risk), binary classified as {p2['prediction']}, module marked {p3['prediction']}, "
                f"and commit flagged as {res['prediction']} with {int(crit)} critical violations and "
                f"{int(sqale)} min SQALE technical debt. Needs immediate security patch and refactoring."
            )
            complete_stage(4, cur_title, cur_pillar, res, handoff={"sonar_metrics": sonar_in, "draft_issue_text": auto_issue})
            st.session_state.active_step = 5
            st.rerun()

    # ===== TAHAP 5: TICKET TAGGER (TEKS) =====
    elif step == 5:
        enforce_gate(5)
        p4 = st.session_state.pipeline_results[4]
        st.markdown(
            f'<div class="handoff-box"><b>Koneksi dari Tahap 4 (Technical Debt v2):</b> Status commit = <b>{p4["prediction"]}</b>. '
            f'Draf laporan tiket isu terisi otomatis dari temuan Tahap 1–4 dan dapat disunting sebelum dijalankan.</div>',
            unsafe_allow_html=True,
        )
        issue_txt = st.text_area(
            "Judul & Deskripsi Tiket Isu GitHub:",
            value=st.session_state.shared_artifacts.get("draft_issue_text", ""),
            height=150,
        )
        if st.button("Jalankan Tahap 5 dan Teruskan ke Tahap 6", type="primary"):
            res = infer_stage5_ticket_tagger(issue_txt)
            complete_stage(5, cur_title, cur_pillar, res, handoff={"issue_text": issue_txt, "ticket_tag": res["prediction"]})
            st.session_state.active_step = 6
            st.rerun()

    # ===== TAHAP 6: RAFLI TEKS (ESKALASI LAPORAN BUG) =====
    elif step == 6:
        enforce_gate(6)
        p5 = st.session_state.pipeline_results[5]
        st.markdown(
            f'<div class="handoff-box"><b>Koneksi dari Tahap 5 (Ticket Tagger):</b> Tiket diklasifikasikan sebagai '
            f'<b>{p5["prediction"].upper()}</b> ({p5["confidence"]:.1%}). Teks diteruskan ke analisis lanjutan Tahap 6.</div>',
            unsafe_allow_html=True,
        )
        issue_txt_6 = st.text_area(
            "Teks Laporan Isu (terusan otomatis dari Tahap 5):",
            value=st.session_state.shared_artifacts.get("issue_text", ""),
            height=140,
        )
        if st.button("Jalankan Tahap 6 dan Buka Tahap 7", type="primary"):
            res = infer_stage6_rafli_text(issue_txt_6, stage5_tag=p5["prediction"])
            auto_research_query = (
                f"Static analysis and automated mitigation for C/C++ memory vulnerability ({st.session_state.pipeline_results[1]['prediction']}), "
                f"PE binary malware classification ({st.session_state.pipeline_results[2]['prediction']}), "
                f"and software technical debt fault prediction. Issue context: {issue_txt_6}"
            )
            complete_stage(6, cur_title, cur_pillar, res, handoff={"research_doc_text": auto_research_query})
            st.session_state.active_step = 7
            st.rerun()

    # ===== TAHAP 7: ARXIV 11 KELAS (DOKUMEN) =====
    elif step == 7:
        enforce_gate(7)
        p6 = st.session_state.pipeline_results[6]
        st.markdown(
            f'<div class="handoff-box"><b>Koneksi dari Tahap 6 (Analisis Isu):</b> Status eskalasi = <b>{p6["prediction"]}</b>. '
            f'Ringkasan teknis disusun otomatis untuk memetakan bidang riset rujukan pada 11 kelas arXiv.</div>',
            unsafe_allow_html=True,
        )
        doc_in = st.text_area(
            "Abstrak / Deskripsi Teknis Masalah (arXiv 11 Kelas):",
            value=st.session_state.shared_artifacts.get("research_doc_text", ""),
            height=150,
        )
        if st.button("Jalankan Tahap 7 dan Buka Tahap 8", type="primary"):
            res = infer_stage7_arxiv(doc_in)
            complete_stage(7, cur_title, cur_pillar, res, handoff={"arxiv_domain": res["prediction"]})
            st.session_state.active_step = 8
            st.rerun()

    # ===== TAHAP 8: WEBSCREENSHOTS (GAMBAR) =====
    elif step == 8:
        enforce_gate(8)
        p7 = st.session_state.pipeline_results[7]
        st.markdown(
            f'<div class="handoff-box"><b>Koneksi dari Tahap 7 (arXiv):</b> Bidang riset solusi = <b>{p7["prediction"]}</b> '
            f'({p7["raw"].get("domain_desc", "")}). Unggah screenshot halaman web untuk klasifikasi domain visual.</div>',
            unsafe_allow_html=True,
        )
        col_u, col_s = st.columns([3, 1])
        with col_s:
            if st.button("Muat Sampel Screenshot", use_container_width=True):
                st.session_state.shared_artifacts["web_screenshot_bytes"] = make_sample_web_screenshot()
        with col_u:
            up_web = st.file_uploader("Unggah Screenshot Halaman Web (.png/.jpg):", type=["png", "jpg", "jpeg"])
            if up_web:
                st.session_state.shared_artifacts["web_screenshot_bytes"] = up_web.read()

        web_bytes = st.session_state.shared_artifacts.get("web_screenshot_bytes")
        if web_bytes:
            st.image(web_bytes, caption="Pratinjau Screenshot Web (otomatis diteruskan ke Tahap 9)", width=360)

        if st.button("Jalankan Tahap 8 dan Teruskan ke Tahap 9", type="primary"):
            if not web_bytes:
                st.warning("Unggah screenshot web atau klik 'Muat Sampel Screenshot'.")
            else:
                res = infer_stage8_webscreenshots(web_bytes)
                complete_stage(8, cur_title, cur_pillar, res, handoff={"web_domain": res["prediction"]})
                st.session_state.active_step = 9
                st.rerun()

    # ===== TAHAP 9: WEBSRC (MULTIMODAL SCREENSHOT + HTML + QA) =====
    elif step == 9:
        enforce_gate(9)
        p8 = st.session_state.pipeline_results[8]
        web_bytes = st.session_state.shared_artifacts.get("web_screenshot_bytes")
        st.markdown(
            f'<div class="handoff-box"><b>Koneksi dari Tahap 8 (WebScreenshots):</b> Domain halaman teridentifikasi sebagai '
            f'<b>{p8["prediction"].upper()}</b> ({p8["confidence"]:.1%}). Screenshot dari Tahap 8 otomatis dipakai di Tahap 9 (WebSRC).</div>',
            unsafe_allow_html=True,
        )
        c_img, c_form = st.columns([1, 2])
        with c_img:
            if web_bytes:
                st.image(web_bytes, caption="Screenshot otomatis dari Tahap 8", use_container_width=True)
        with c_form:
            html_in = st.text_area("Potongan HTML/DOM Halaman Web:", value=SAMPLE_HTML, height=160)
            qa_in   = st.text_input("Pertanyaan Verifikasi Elemen Web (WebSRC QA):", value="Berapa Harga Paket atau Status Sistem pada halaman ini?")

        if st.button("Jalankan Tahap 9 dan Buka Tahap 10", type="primary"):
            res = infer_stage9_websrc(web_bytes, html_in, qa_in)
            complete_stage(9, cur_title, cur_pillar, res)
            st.session_state.active_step = 10
            st.rerun()

    # ===== TAHAP 10: PENGGABUNGAN AKHIR 9 MODEL + SINTESIS RAG =====
    elif step == 10:
        if len(st.session_state.pipeline_results) < TOTAL_MODEL_STEPS:
            st.error(f"Tahap 10 terkunci! Baru {len(st.session_state.pipeline_results)}/{TOTAL_MODEL_STEPS} model selesai.")
            st.stop()

        rows = [st.session_state.pipeline_results[k] for k in range(1, 10)]
        df_res = pd.DataFrame([{
            "Tahap": r["step"],
            "Proses / Model": r["stage_name"],
            "Pilar Audit": r["pillar"],
            "Prediksi": r["prediction"],
            "Confidence": f"{r['confidence']*100:.1f}%",
            "Skor Risiko": round(r["risk_score"] * 100, 1),
            "Mode Inferensi": r["mode"],
            "Ringkasan": r["detail"],
        } for r in rows])

        pillar_scores: Dict[str, float] = {}
        for p_name in [
            "Keamanan Kode & Biner",
            "Kualitas Struktur & Technical Debt",
            "Triase Isu & Pemetaan Solusi",
            "Integritas Web & Antarmuka",
        ]:
            vals = [r["risk_score"] * 100.0 for r in rows if r["pillar"] == p_name]
            pillar_scores[p_name] = round(float(np.mean(vals)), 1)

        composite_risk = round(
            0.35 * pillar_scores["Keamanan Kode & Biner"]
            + 0.30 * pillar_scores["Kualitas Struktur & Technical Debt"]
            + 0.20 * pillar_scores["Triase Isu & Pemetaan Solusi"]
            + 0.15 * pillar_scores["Integritas Web & Antarmuka"],
            1,
        )
        health_score = round(100.0 - composite_risk, 1)
        verdict = "KRITIS — Tunda Rilis" if composite_risk >= 65 else ("WASPADA — Perlu Mitigasi" if composite_risk >= 35 else "SEHAT — Layak Rilis")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Composite Risk Index", f"{composite_risk:.1f} / 100")
        m2.metric("Overall Health Score", f"{health_score:.1f} / 100")
        m3.metric("Model Terintegrasi", "9 / 9 Selesai")
        m4.metric("Keputusan Gabungan", verdict)

        st.markdown("### Matriks Penggabungan Hasil 9 Model")
        st.dataframe(df_res, use_container_width=True, hide_index=True)

        fig, ax = plt.subplots(figsize=(10, 3.6))
        p_names = list(pillar_scores.keys())
        p_vals  = list(pillar_scores.values())
        colors  = ["#DC2626" if v >= 65 else ("#D97706" if v >= 35 else "#0F766E") for v in p_vals]
        ax.barh(p_names[::-1], p_vals[::-1], color=colors[::-1], height=0.55)
        ax.set_xlim(0, 108)
        ax.set_xlabel("Skor Risiko Pilar (0 = Aman, 100 = Kritis)")
        ax.set_title("Profil Risiko Terpadu 4 Pilar Audit (Gabungan 9 Model Kelompok 1)", fontweight="bold")
        for i, v in enumerate(p_vals[::-1]):
            ax.text(v + 1.5, i, f"{v:.1f}/100", va="center", fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig)

        st.markdown("### Diagnosis & Rekomendasi Terpadu (Unified RAG FAISS + Gemini)")
        if st.session_state.final_synthesis is None:
            with st.spinner("Menghubungkan seluruh 9 hasil dengan Unified RAG FAISS Kelompok 1..."):
                st.session_state.final_synthesis = synthesize_9_stage_audit(
                    st.session_state.pipeline_results, pillar_scores, composite_risk
                )

        syn = st.session_state.final_synthesis
        if syn.get("llm_error"):
            st.warning(f"Gemini API tidak merespons ({syn['llm_error']}). Menampilkan sintesis deterministik.")
        st.markdown(syn["synthesis"])

        if syn["sources"]:
            with st.expander(f"Lihat {len(syn['sources'])} Sumber Bukti dari Unified RAG FAISS"):
                for i, s in enumerate(syn["sources"], 1):
                    st.markdown(f"**{i}. `{s['source']}`** ({s['member']} · {s['modality']}, skor `{s['score']:.3f}`)\n> {s['text'][:350]}...")

        export_md = (
            f"# Laporan Audit Terpadu 9 Model — Kelompok 1\n"
            f"- Waktu: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"- Composite Risk Index: **{composite_risk:.1f}/100** | Health Score: **{health_score:.1f}/100** | Keputusan: **{verdict}**\n\n"
            f"## Tabel Hasil 9 Model\n"
            + df_res.to_markdown(index=False)
            + "\n\n## Sintesis Terpadu RAG\n"
            + syn["synthesis"]
        )
        export_json = json.dumps({
            "timestamp": datetime.now().isoformat(),
            "composite_risk": composite_risk,
            "health_score": health_score,
            "verdict": verdict,
            "pillar_scores": pillar_scores,
            "stages": df_res.to_dict(orient="records"),
        }, indent=2, ensure_ascii=False)

        dl1, dl2 = st.columns(2)
        dl1.download_button("Unduh Laporan Terpadu (.md)", export_md, file_name="Laporan_Audit_9Model_Kelompok1.md", use_container_width=True)
        dl2.download_button("Unduh Ringkasan JSON (.json)", export_json, file_name="Laporan_Audit_9Model_Kelompok1.json", use_container_width=True)

    if step <= 9 and st.session_state.pipeline_results:
        with st.expander(f"Lihat Hasil Tahap Sebelumnya ({len(st.session_state.pipeline_results)}/9 selesai)"):
            mini_df = pd.DataFrame([{
                "Tahap": k,
                "Model": v["stage_name"],
                "Prediksi": v["prediction"],
                "Confidence": f"{v['confidence']*100:.1f}%",
                "Risiko": f"{v['risk_score']*100:.1f}/100",
            } for k, v in sorted(st.session_state.pipeline_results.items())])
            st.dataframe(mini_df, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# TAB 2: PYSPARK UNIFIED ANALYTICS (SINGLE-LOAD 9 PARQUET)
# ------------------------------------------------------------------------------
with tab_pyspark:
    st.subheader("PySpark Single-Load Unified Analytics (9 Dataset Terstandar — 11 Kolom)")
    ana = load_unified_analytics()
    if not ana["available"]:
        st.info("Folder `rag_store/pyspark_unified/` belum berisi file `.parquet`.")
    else:
        k1, k2, k3 = st.columns(3)
        k1.metric("Engine Pembacaan", ana["engine"])
        k2.metric("Total File Parquet", f"{ana['num_files']} Dataset")
        k3.metric("Total Baris Terintegrasi", f"{ana['total_rows']:,}")
        st.dataframe(ana["summary_by_dataset"], use_container_width=True, hide_index=True)

        fig, ax = plt.subplots(figsize=(11, 4))
        s_df = ana["summary_by_dataset"].copy()
        s_df["label"] = s_df["member_name"] + " · " + s_df["modality"] + " (" + s_df["platform_domain"] + ")"
        ax.barh(s_df["label"][::-1], s_df["accuracy_pct"][::-1], color="#1E3A5F")
        ax.set_xlim(0, 108)
        ax.set_xlabel("Akurasi Evaluasi (%)")
        ax.set_title("Perbandingan Akurasi Lintas 9 Dataset Terstandar Kelompok 1", fontweight="bold")
        for i, v in enumerate(s_df["accuracy_pct"][::-1]):
            ax.text(v + 1.2, i, f"{v:.1f}%", va="center", fontsize=8.5, fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig)

# ------------------------------------------------------------------------------
# TAB 3: UNIFIED RAG ASSISTANT (FAISS + GEMINI + KONTEKS AUDIT AKTIF)
# ------------------------------------------------------------------------------
with tab_rag:
    st.subheader("Unified RAG Assistant (Hasil Terbaru 9 Model + Audit Aktif)")
    idx_obj, df_ch, _, manifest = load_rag_resources()
    g_status = get_gemini_status()

    n_chunks = int(manifest.get("total_chunks", len(df_ch) if df_ch is not None else 0))
    faiss_txt = f"Aktif ({n_chunks:,} chunks)" if idx_obj is not None else "Belum dimuat"
    faiss_dot = "dot-green" if idx_obj is not None else "dot-amber"
    llm_txt   = f"Terhubung ({g_status['model']} · {g_status['mode']})" if g_status["configured"] else "Belum terkonfigurasi"
    llm_dot   = "dot-green" if g_status["configured"] else "dot-amber"

    st.markdown(
        f"""
        <div class="rag-status-bar">
            <span><span class="{faiss_dot}">●</span> <b>FAISS Vector Index:</b> {faiss_txt}</span>
            <span><span class="{llm_dot}">●</span> <b>LLM Synthesizer:</b> {llm_txt}</span>
            <span><span class="dot-navy">●</span> <b>Sesi Audit Aktif:</b> {len(st.session_state.pipeline_results)} / 9 tahap selesai</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for msg in st.session_state.rag_chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    q = st.chat_input("Tanyakan hasil terbaru 9 model, metrik dataset, atau diagnosis sesi audit aktif...")
    if q:
        st.session_state.rag_chat_history.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            with st.spinner("Mencari bukti di FAISS & menyusun jawaban..."):
                ans = answer_rag_query(q, pipeline_results=st.session_state.pipeline_results or None, top_k=6)
            st.markdown(ans["answer"])
            if ans["sources"]:
                with st.expander(f"Sumber Bukti RAG ({len(ans['sources'])} dokumen)"):
                    for i, s in enumerate(ans["sources"], 1):
                        st.markdown(f"**{i}. `{s['source']}`** ({s['member']} · {s['modality']}, sim `{s['score']:.3f}`)")
        st.session_state.rag_chat_history.append({"role": "assistant", "content": ans["answer"]})