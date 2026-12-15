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
    get_gemini_api_key,
    load_rag_resources,
    synthesize_9_stage_audit,
)
from src.ui_theme import (
    PALETTE,
    inject_anti_slop_theme,
    render_empty_state,
    render_handoff_banner,
    render_kpi_strip,
    render_sidebar_header,
    render_stage_header,
    render_status_bar,
    style_matplotlib_axis,
)

st.set_page_config(
    page_title="Kelompok 1 — Sistem Audit 9-Model & RAG",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_anti_slop_theme()

TOTAL_MODEL_STEPS = 9

PIPELINE_STAGES = [
    (1,  "Audit Kerentanan Kode",         "Reza (09020624041) · Teks · Draper VDISC",             "Keamanan Kode & Biner"),
    (2,  "Deteksi Malware Biner",         "Rafli (09020624038) · Gambar · MaleVis 26 Kelas",      "Keamanan Kode & Biner"),
    (3,  "Analisis Modul Bug-Prone",      "Rafli (09020624038) · Dokumen · Unified Bug OO",      "Kualitas Struktur & Technical Debt"),
    (4,  "Prediksi Technical Debt",       "Fahmud (09030624071) · Dokumen · TD v2.0.1 Ensemble",  "Kualitas Struktur & Technical Debt"),
    (5,  "Triase Tiket Isu Otomatis",     "Fahmud (09030624071) · Teks · GitHub Ticket Tagger",   "Triase Isu & Pemetaan Solusi"),
    (6,  "Eskalasi & Verifikasi Isu",     "Rafli (09020624038) · Teks · Issue Text Classifier",   "Triase Isu & Pemetaan Solusi"),
    (7,  "Pemetaan Domain Riset Solusi",  "Reza (09020624041) · Dokumen · arXiv 11 Kelas",        "Triase Isu & Pemetaan Solusi"),
    (8,  "Klasifikasi Domain Visual Web", "Reza (09020624041) · Gambar · WebScreenshots",          "Integritas Web & Antarmuka"),
    (9,  "Verifikasi QA DOM Multimodal",  "Fahmud (09030624071) · Multimodal · WebSRC V-PLM++",   "Integritas Web & Antarmuka"),
    (10, "Penggabungan Akhir & RAG",      "Unified Synthesis 9 Model + FAISS + Gemini",           "Sintesis Terpadu"),
]

SAMPLE_C_CODE = """void copy_user_payload(char *user_input) {
    char buffer[64];
    strcpy(buffer, user_input);
    sprintf(buffer, "Payload: %s", user_input);
    printf("%s\\n", buffer);
}"""

SAMPLE_HTML_SNIPPET = """<main>
  <h1>Portal Layanan Audit Keamanan Web</h1>
  <table>
    <tr><th>Status Layanan</th><td>Aktif &amp; Terverifikasi TLS 1.3</td></tr>
    <tr><th>Versi Modul</th><td>v2.4.1-release</td></tr>
  </table>
  <button type="submit">Kirim Laporan Audit</button>
</main>"""

SAMPLE_WEBMQ_QUESTION = "Apa status layanan pada halaman ini?"


def make_sample_ui_screenshot() -> bytes:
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


def _init_session_state() -> None:
    defaults: Dict[str, Any] = {
        "unlocked_step": 1,
        "active_step": 1,
        "pipeline_results": {},
        "shared_artifacts": {},
        "final_synthesis": None,
        "rag_chat_history": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_session_state()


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
        st.error(f"Tahap {required_step} masih terkunci. Selesaikan Tahap {required_step - 1} terlebih dahulu.")
        st.stop()


def _risk_tone(score_100: float) -> str:
    if score_100 >= 65.0:
        return "crimson"
    if score_100 >= 35.0:
        return "amber"
    return "teal"


with st.sidebar:
    done_count = len(st.session_state.pipeline_results)
    render_sidebar_header(done_count, TOTAL_MODEL_STEPS)

    for sid, title, subtitle, _ in PIPELINE_STAGES:
        is_done = (sid in st.session_state.pipeline_results) if sid <= 9 else (st.session_state.final_synthesis is not None)
        is_locked = sid > st.session_state.unlocked_step
        is_active = (sid == st.session_state.active_step)

        label = f"{sid:02d}  {title}  [Selesai]" if is_done else f"{sid:02d}  {title}"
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

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    if st.button("Reset Alur Audit", use_container_width=True):
        st.session_state.unlocked_step = 1
        st.session_state.active_step = 1
        st.session_state.pipeline_results = {}
        st.session_state.shared_artifacts = {}
        st.session_state.final_synthesis = None
        st.rerun()


tab_pipeline, tab_pyspark, tab_rag = st.tabs([
    "Alur Audit Berantai (Tahap 1–10)",
    "PySpark Unified Analytics (9 Dataset)",
    "Unified RAG Assistant (FAISS + Gemini)",
])

with tab_pipeline:
    step = st.session_state.active_step
    _, cur_title, cur_sub, cur_pillar = PIPELINE_STAGES[step - 1]
    cur_done = (step in st.session_state.pipeline_results) if step <= 9 else (st.session_state.final_synthesis is not None)

    render_stage_header(
        step=step,
        total_steps=10,
        title=cur_title,
        subtitle=cur_sub,
        pillar=cur_pillar,
        is_done=cur_done,
    )

    if step == 1:
        col_a, col_b = st.columns([4, 1], vertical_alignment="bottom")
        with col_a:
            st.markdown("Masukkan fungsi kode C/C++ untuk pemindaian kerentanan statis (Draper VDISC).")
        with col_b:
            if st.button("Muat Sampel Kode", use_container_width=True):
                st.session_state["input_s1_code"] = SAMPLE_C_CODE
        code_in = st.text_area(
            "Fungsi Kode C/C++ (Draper VDISC):",
            value=st.session_state.get("input_s1_code", SAMPLE_C_CODE),
            height=190,
            label_visibility="collapsed",
        )
        if st.button("Jalankan Tahap 1 dan Buka Tahap 2", type="primary"):
            res = infer_stage1_vdisc(code_in)
            byte_png = bytes_to_malevis_rgb(code_in.encode("utf-8"), size=224)
            complete_stage(1, cur_title, cur_pillar, res, handoff={"raw_code": code_in, "auto_byteplot_png": byte_png})
            st.session_state.active_step = 2
            st.rerun()

    elif step == 2:
        enforce_gate(2)
        p1 = st.session_state.pipeline_results[1]
        render_handoff_banner(
            "Koneksi dari Tahap 1 (VDISC)",
            f"Status kode = {p1['prediction']} (Risk {p1['risk_score']*100:.1f}/100). Byte kode dikonversi otomatis menjadi citra RGB MaleVis 224x224.",
            tone=_risk_tone(p1["risk_score"] * 100.0),
        )
        mode_img = st.radio(
            "Sumber Citra MaleVis (26 Kelas):",
            ["Konversi Otomatis Kode Tahap 1", "Unggah Citra Byte-Plot MaleVis"],
            horizontal=True,
        )
        img_bytes = st.session_state.shared_artifacts.get("auto_byteplot_png") if mode_img.startswith("Konversi") else None
        if mode_img.startswith("Konversi") and img_bytes:
            st.image(img_bytes, caption="Citra RGB Byte-Plot 224x224 dari Kode Tahap 1", width=230)
        else:
            up = st.file_uploader("Unggah gambar byte-plot MaleVis (.png/.jpg):", type=["png", "jpg", "jpeg"])
            if up:
                img_bytes = up.read()
                st.image(img_bytes, caption="Citra MaleVis diunggah", width=230)
        if st.button("Jalankan Tahap 2 dan Buka Tahap 3", type="primary", disabled=not bool(img_bytes)) and img_bytes:
            res = infer_stage2_malevis(img_bytes, stage1_risk=p1["risk_score"])
            complete_stage(2, cur_title, cur_pillar, res)
            st.session_state.active_step = 3
            st.rerun()

    elif step == 3:
        enforce_gate(3)
        p1 = st.session_state.pipeline_results[1]
        p2 = st.session_state.pipeline_results[2]
        render_handoff_banner(
            "Koneksi dari Tahap 1–2",
            f"VDISC = {p1['prediction']} | MaleVis = {p2['prediction']}. Evaluasi kerawanan bug modul berdasarkan metrik OO Unified Bug (Rafli).",
            tone=_risk_tone(max(p1["risk_score"], p2["risk_score"]) * 100.0),
        )
        c1, c2, c3, c4, c5 = st.columns(5)
        wmc = c1.number_input("WMC", min_value=0.0, value=26.0)
        cbo = c2.number_input("CBO", min_value=0.0, value=14.0)
        rfc = c3.number_input("RFC", min_value=0.0, value=48.0)
        lloc = c4.number_input("LLOC", min_value=1.0, value=240.0)
        mccc = c5.number_input("McCC", min_value=1.0, value=11.0)
        if st.button("Jalankan Tahap 3 dan Buka Tahap 4", type="primary"):
            metrics_dict = {"WMC": wmc, "CBO": cbo, "RFC": rfc, "LLOC": lloc, "McCC": mccc}
            res = infer_stage3_unified_bug(metrics_dict)
            complete_stage(3, cur_title, cur_pillar, res, handoff={"oo_metrics": metrics_dict})
            st.session_state.active_step = 4
            st.rerun()

    elif step == 4:
        enforce_gate(4)
        p1 = st.session_state.pipeline_results[1]
        p2 = st.session_state.pipeline_results[2]
        p3 = st.session_state.pipeline_results[3]
        render_handoff_banner(
            "Koneksi dari Tahap 3 (Unified Bug)",
            f"Modul = {p3['prediction']} (Risk {p3['risk_score']*100:.1f}/100). Evaluasi Technical Debt v2.0.1 menggunakan metrik SonarQube (Fahmud).",
            tone=_risk_tone(p3["risk_score"] * 100.0),
        )
        c1, c2, c3 = st.columns(3)
        crit = c1.number_input("CRITICAL_VIOLATIONS", min_value=0.0, value=3.0)
        major = c2.number_input("MAJOR_VIOLATIONS", min_value=0.0, value=11.0)
        cog = c3.number_input("COGNITIVE_COMPLEXITY", min_value=0.0, value=34.0)
        c4, c5, c6 = st.columns(3)
        vuln = c4.number_input("VULNERABILITIES", min_value=0.0, value=2.0)
        smells = c5.number_input("CODE_SMELLS", min_value=0.0, value=22.0)
        sqale = c6.number_input("SQALE_INDEX (menit)", min_value=0.0, value=240.0)
        if st.button("Jalankan Tahap 4 dan Buka Tahap 5", type="primary"):
            sonar = {
                "CRITICAL_VIOLATIONS": crit,
                "MAJOR_VIOLATIONS": major,
                "COGNITIVE_COMPLEXITY": cog,
                "VULNERABILITIES": vuln,
                "CODE_SMELLS": smells,
                "SQALE_INDEX": sqale,
            }
            res = infer_stage4_technical_debt(sonar, stage3_risk=p3["risk_score"])
            draft_issue = (
                f"[Security & Technical Debt Audit] Static scan reported {p1['prediction']} in C/C++ buffer handler, "
                f"MaleVis binary scan reported {p2['prediction']}, Unified Bug classified {p3['prediction']}, "
                f"and TD v2.0.1 flagged {res['prediction']} (Critical={int(crit)}, Vuln={int(vuln)}). "
                f"Immediate memory safety patch and code refactoring required."
            )
            complete_stage(4, cur_title, cur_pillar, res, handoff={"draft_issue_text": draft_issue})
            st.session_state.active_step = 5
            st.rerun()

    elif step == 5:
        enforce_gate(5)
        p4 = st.session_state.pipeline_results[4]
        render_handoff_banner(
            "Koneksi dari Tahap 4 (Technical Debt v2.0.1)",
            f"Status commit = {p4['prediction']}. Draf laporan isu disusun otomatis untuk triase GitHub Ticket Tagger (Fahmud).",
            tone=_risk_tone(p4["risk_score"] * 100.0),
        )
        issue_in = st.text_area(
            "Teks Laporan Isu (GitHub Ticket Tagger):",
            value=st.session_state.shared_artifacts.get("draft_issue_text", ""),
            height=150,
        )
        if st.button("Jalankan Tahap 5 dan Teruskan ke Tahap 6", type="primary"):
            res = infer_stage5_ticket_tagger(issue_in)
            complete_stage(5, cur_title, cur_pillar, res, handoff={"issue_text": issue_in, "ticket_tag": res["prediction"]})
            st.session_state.active_step = 6
            st.rerun()

    elif step == 6:
        enforce_gate(6)
        p5 = st.session_state.pipeline_results[5]
        render_handoff_banner(
            "Koneksi dari Tahap 5 (Ticket Tagger)",
            f"Kategori awal = {p5['prediction']}. Verifikasi dan eskalasi prioritas laporan isu oleh model teks Rafli.",
            tone=_risk_tone(p5["risk_score"] * 100.0),
        )
        issue_6 = st.text_area(
            "Teks Isu untuk Verifikasi & Eskalasi Prioritas (Rafli):",
            value=st.session_state.shared_artifacts.get("issue_text", ""),
            height=150,
        )
        if st.button("Jalankan Tahap 6 dan Teruskan ke Tahap 7", type="primary"):
            res = infer_stage6_rafli_text(issue_6, stage5_tag=str(st.session_state.shared_artifacts.get("ticket_tag", "bug")))
            complete_stage(6, cur_title, cur_pillar, res, handoff={"doc_text_7": issue_6})
            st.session_state.active_step = 7
            st.rerun()

    elif step == 7:
        enforce_gate(7)
        p6 = st.session_state.pipeline_results[6]
        render_handoff_banner(
            "Koneksi dari Tahap 6 (Verifikasi Isu)",
            f"Hasil eskalasi = {p6['prediction']}. Teks teknis diteruskan untuk pemetaan bidang riset ilmiah pada arXiv 11 Kelas (Reza).",
            tone="teal",
        )
        doc_7 = st.text_area(
            "Abstrak / Teks Teknis untuk Klasifikasi arXiv 11 Kelas:",
            value=st.session_state.shared_artifacts.get("doc_text_7", ""),
            height=150,
        )
        if st.button("Jalankan Tahap 7 dan Buka Tahap 8", type="primary"):
            res = infer_stage7_arxiv(doc_7)
            complete_stage(7, cur_title, cur_pillar, res)
            st.session_state.active_step = 8
            st.rerun()

    elif step == 8:
        enforce_gate(8)
        render_handoff_banner(
            "Koneksi dari Tahap 7",
            "Unggah tangkapan layar halaman web untuk klasifikasi domain visual WebScreenshots ConvNeXt-Tiny (Reza).",
            tone="navy",
        )
        if st.button("Gunakan Sampel Screenshot Web"):
            st.session_state.shared_artifacts["ui_screenshot_bytes"] = make_sample_ui_screenshot()
        up_ui = st.file_uploader("Unggah Screenshot Web (.png/.jpg):", type=["png", "jpg", "jpeg"])
        if up_ui:
            st.session_state.shared_artifacts["ui_screenshot_bytes"] = up_ui.read()
        ui_bytes = st.session_state.shared_artifacts.get("ui_screenshot_bytes")
        if ui_bytes:
            st.image(ui_bytes, caption="Screenshot Web (akan diteruskan otomatis ke Tahap 9)", width=340)
        if st.button("Jalankan Tahap 8 dan Teruskan ke Tahap 9", type="primary", disabled=not bool(ui_bytes)) and ui_bytes:
            res = infer_stage8_webscreenshots(ui_bytes)
            complete_stage(8, cur_title, cur_pillar, res)
            st.session_state.active_step = 9
            st.rerun()

    elif step == 9:
        enforce_gate(9)
        p8 = st.session_state.pipeline_results[8]
        ui_bytes = st.session_state.shared_artifacts.get("ui_screenshot_bytes")
        render_handoff_banner(
            "Koneksi dari Tahap 8 (WebScreenshots)",
            f"Domain visual terdeteksi = {p8['prediction']}. Screenshot yang sama diverifikasi bersama struktur HTML DOM pada WebSRC (Fahmud).",
            tone="teal",
        )
        if ui_bytes:
            st.image(ui_bytes, caption="Screenshot otomatis dari Tahap 8", width=340)
        html_in = st.text_area("Potongan HTML DOM Halaman Web:", value=SAMPLE_HTML_SNIPPET, height=150)
        q_web = st.text_input("Pertanyaan Verifikasi Elemen Web (WebSRC):", value=SAMPLE_WEBMQ_QUESTION)
        if st.button("Jalankan Tahap 9 dan Buka Penggabungan Akhir (Tahap 10)", type="primary", disabled=not bool(ui_bytes)) and ui_bytes:
            res = infer_stage9_websrc(ui_bytes, html_in, q_web)
            complete_stage(9, cur_title, cur_pillar, res)
            st.session_state.active_step = 10
            st.rerun()

    elif step == 10:
        if len(st.session_state.pipeline_results) < TOTAL_MODEL_STEPS:
            st.error(f"Tahap 10 terkunci. Baru {len(st.session_state.pipeline_results)}/{TOTAL_MODEL_STEPS} model selesai.")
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
            + 0.25 * pillar_scores["Kualitas Struktur & Technical Debt"]
            + 0.25 * pillar_scores["Triase Isu & Pemetaan Solusi"]
            + 0.15 * pillar_scores["Integritas Web & Antarmuka"],
            1,
        )
        health_score = round(100.0 - composite_risk, 1)
        verdict = (
            "KRITIS — Tunda Rilis"
            if composite_risk >= 65
            else ("WASPADA — Perlu Mitigasi" if composite_risk >= 35 else "SEHAT — Layak Rilis")
        )
        verdict_tone = _risk_tone(composite_risk)

        render_kpi_strip([
            {"label": "Composite Risk Index", "value": f"{composite_risk:.1f} / 100", "sublabel": "Bobot 35 / 25 / 25 / 15%", "tone": verdict_tone},
            {"label": "Overall Health Score", "value": f"{health_score:.1f} / 100", "sublabel": "100 - Composite Risk", "tone": "teal" if health_score >= 65 else verdict_tone},
            {"label": "Model Terintegrasi", "value": "9 / 9 Selesai", "sublabel": "Sequential Gated Pipeline", "tone": "navy"},
            {"label": "Keputusan Gabungan", "value": verdict, "sublabel": "Rekomendasi rilis akhir", "tone": verdict_tone},
        ])

        st.markdown("### Matriks Penggabungan Hasil 9 Model")
        st.dataframe(df_res, use_container_width=True, hide_index=True)

        fig, ax = plt.subplots(figsize=(9.5, 3.4))
        p_names = list(pillar_scores.keys())
        p_vals = list(pillar_scores.values())
        colors = [
            PALETTE["crimson_600"] if v >= 65 else (PALETTE["amber_600"] if v >= 35 else PALETTE["teal_700"])
            for v in p_vals
        ]
        ax.barh(p_names[::-1], p_vals[::-1], color=colors[::-1], height=0.52)
        ax.set_xlim(0, 110)
        style_matplotlib_axis(
            ax,
            title="Profil Risiko Terpadu 4 Pilar Audit (Gabungan 9 Model Kelompok 1)",
            xlabel="Skor Risiko Pilar (0 = Aman, 100 = Kritis)",
        )
        for i, v in enumerate(p_vals[::-1]):
            ax.text(v + 1.5, i, f"{v:.1f}/100", va="center", fontsize=9, fontweight="bold", color=PALETTE["text_primary"])
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.markdown("### Diagnosis dan Rekomendasi Terpadu (Unified RAG FAISS + Gemini)")
        if st.session_state.final_synthesis is None:
            with st.spinner("Menghubungkan seluruh 9 hasil dengan Unified RAG FAISS Kelompok 1..."):
                st.session_state.final_synthesis = synthesize_9_stage_audit(
                    st.session_state.pipeline_results,
                    pillar_scores,
                    composite_risk,
                )
        syn = st.session_state.final_synthesis
        st.markdown(syn["synthesis"])

        export_md = (
            f"# Laporan Audit Terpadu 9 Model — Kelompok 1\n"
            f"- Waktu: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"- Composite Risk Index: **{composite_risk:.1f}/100** | Health Score: **{health_score:.1f}/100** | Keputusan: **{verdict}**\n\n"
            + df_res.to_markdown(index=False)
            + "\n\n## Sintesis Terpadu RAG\n"
            + syn["synthesis"]
        )
        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "Unduh Laporan Terpadu (.md)",
            export_md,
            file_name="Laporan_Audit_9Model_Kelompok1.md",
            use_container_width=True,
        )
        dl2.download_button(
            "Unduh Ringkasan JSON (.json)",
            json.dumps(
                {
                    "composite_risk": composite_risk,
                    "health_score": health_score,
                    "verdict": verdict,
                    "pillar_scores": pillar_scores,
                    "stages": df_res.to_dict(orient="records"),
                },
                indent=2,
                ensure_ascii=False,
            ),
            file_name="Laporan_Audit_9Model_Kelompok1.json",
            use_container_width=True,
        )

    if step <= 9 and st.session_state.pipeline_results:
        with st.expander(f"Ringkasan Hasil Tahap Sebelumnya ({len(st.session_state.pipeline_results)}/9 selesai)"):
            mini_df = pd.DataFrame([{
                "Tahap": k,
                "Model": v["stage_name"],
                "Prediksi": v["prediction"],
                "Confidence": f"{v['confidence']*100:.1f}%",
                "Risiko": f"{v['risk_score']*100:.1f}/100",
            } for k, v in sorted(st.session_state.pipeline_results.items())])
            st.dataframe(mini_df, use_container_width=True, hide_index=True)

with tab_pyspark:
    st.subheader("PySpark Single-Load Unified Analytics (9 Dataset Terstandar — 11 Kolom)")
    ana = load_unified_analytics()
    if not ana["available"]:
        render_empty_state(
            title="Data Parquet PySpark Belum Tersedia",
            description=(
                "Salin 9 file Parquet terstandar (skema 11 kolom hasil notebook "
                "Build_Unified_PySpark_Parquet_+_Unified_RAG_FAISS_v2.ipynb) ke folder "
                "rag_store/pyspark_unified/ untuk mengaktifkan analitik gabungan lintas anggota."
            ),
            action_hint="rag_store/pyspark_unified/01_reza_text.parquet .. 09_fahmud_image.parquet",
        )
    else:
        render_kpi_strip([
            {"label": "Engine Pembacaan", "value": str(ana["engine"]), "tone": "teal"},
            {"label": "Total File Parquet", "value": f"{ana['num_files']} Dataset", "tone": "navy"},
            {"label": "Total Baris Terintegrasi", "value": f"{ana['total_rows']:,}", "tone": "navy"},
        ])

        summary_df = ana["summary_by_dataset"]
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

        if not summary_df.empty and "accuracy_pct" in summary_df.columns:
            st.markdown("#### Perbandingan Akurasi Lintas Anggota & Modalitas")
            labels = [
                f"{row['member_name']} · {row['modality']} ({row['platform_domain']})"
                for _, row in summary_df.iterrows()
            ]
            member_colors = {
                "reza": PALETTE["navy_800"],
                "rafli": PALETTE["teal_700"],
                "fahmud": PALETTE["amber_600"],
            }
            bar_colors = [
                member_colors.get(str(row["member_name"]).strip().lower().split()[0], PALETTE["navy_800"])
                for _, row in summary_df.iterrows()
            ]
            fig_acc, ax_acc = plt.subplots(figsize=(9.5, max(3.2, 0.45 * len(labels))))
            ax_acc.barh(labels[::-1], summary_df["accuracy_pct"].tolist()[::-1], color=bar_colors[::-1], height=0.55)
            ax_acc.set_xlim(0, 110)
            style_matplotlib_axis(
                ax_acc,
                title="Akurasi Evaluasi per Dataset (PySpark Unified 11-Kolom)",
                xlabel="Akurasi (%)",
            )
            for i, val in enumerate(summary_df["accuracy_pct"].tolist()[::-1]):
                ax_acc.text(val + 1.2, i, f"{val:.1f}%", va="center", fontsize=8.5, fontweight="bold", color=PALETTE["text_primary"])
            plt.tight_layout()
            st.pyplot(fig_acc)
            plt.close(fig_acc)

with tab_rag:
    st.subheader("Unified RAG Assistant (Hasil Terbaru 9 Model + Audit Aktif)")
    rag_index, rag_chunks, _, manifest = load_rag_resources()
    has_faiss = rag_index is not None and rag_chunks is not None
    has_gemini = bool(get_gemini_api_key())

    faiss_status = f"Aktif ({manifest.get('total_chunks', len(rag_chunks) if rag_chunks is not None else 0):,} chunks)" if has_faiss else "Indeks belum tersedia di rag_store/"
    gemini_status = "Terhubung (gemini-2.5-flash)" if has_gemini else "Mode Retrieval-Only (GEMINI_API_KEY belum aktif)"
    active_stages_status = f"{len(st.session_state.pipeline_results)} / {TOTAL_MODEL_STEPS} tahap selesai"

    render_status_bar([
        ("FAISS Vector Index", faiss_status, "teal" if has_faiss else "amber"),
        ("LLM Synthesizer", gemini_status, "teal" if has_gemini else "amber"),
        ("Sesi Audit Aktif", active_stages_status, "navy"),
    ])

    for msg in st.session_state.rag_chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    q = st.chat_input("Tanyakan hasil terbaru 9 model, metrik dataset, atau diagnosis sesi audit aktif...")
    if q:
        st.session_state.rag_chat_history.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            with st.spinner("Mencari bukti di FAISS dan menyusun jawaban..."):
                ans = answer_rag_query(
                    q,
                    pipeline_results=st.session_state.pipeline_results or None,
                    top_k=6,
                )
            st.markdown(ans["answer"])
            if ans.get("sources"):
                with st.expander(f"Sumber Bukti FAISS ({len(ans['sources'])} rujukan)"):
                    for idx, src in enumerate(ans["sources"], 1):
                        st.markdown(
                            f"**{idx}. {src['source']}** (`{src['member']} · {src['modality']}`, skor `{src['score']:.3f}`)\n\n"
                            f"{src['text'][:350]}"
                        )
        st.session_state.rag_chat_history.append({"role": "assistant", "content": ans["answer"]})
