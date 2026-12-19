# app.py
"""
Audit Terpadu 9 Model — Kelompok 1 BDA (Reza · Rafli · Fahmud)
- Strict Sequential Gating: Panel 2 terkunci sebelum Panel 1 selesai, dst. (P1 -> P2 -> P3 -> P4)
- 4 Panel Analisis Gabungan (1 Input -> 2 s.d. 3 Model Paralel, 9/9 Model Terpakai)
- Penggabungan Akhir (Late Fusion 4 Pilar + Sintesis Gemini 3.5 Flash-Lite) LANGSUNG MUNCUL di halaman utama
- UI Monokrom Editorial (Anti-AI-Slop, tanpa warna stabilo di belakang teks)
- Akses langsung tanpa auth login
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from ui_theme import (
    inject_css,
    kpi_card,
    badge,
    lock_notice,
    citation_card,
    PLOTLY_LAYOUT,
    PLOTLY_PALETTE,
)
from pyspark_engine import load_unified_analytics
from rag_engine import load_rag_assets, search_faiss, generate_rag_answer, synthesize_fusion_report
from fusion_engine import (
    SAMPLE_CODE_VULN,
    SAMPLE_METRICS,
    SAMPLE_HTML,
    SAMPLE_QUESTION,
    run_panel1_security_fusion,
    run_panel2_structure_debt_fusion,
    build_auto_ticket_draft,
    run_panel3_triage_research_fusion,
    run_panel4_web_dom_fusion,
    compute_composite_fusion,
    build_markdown_report,
    build_json_report,
    generate_sample_web_screenshot,
)

st.set_page_config(
    page_title="Audit Terpadu 9 Model — Kelompok 1 BDA",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()


def _init_state() -> None:
    st.session_state.setdefault("panel_results", {})
    st.session_state.setdefault("active_panel", "P1")
    st.session_state.setdefault("rag_synthesis", "")
    st.session_state.setdefault("rag_citations", [])
    st.session_state.setdefault("rag_model_used", "")
    st.session_state.setdefault("rag_auto_key", "")
    st.session_state.setdefault("chat_messages", [])
    st.session_state.setdefault("p1_code_input", SAMPLE_CODE_VULN)
    st.session_state.setdefault("p3_ticket_input", "")
    st.session_state.setdefault("p4_html_input", SAMPLE_HTML)
    st.session_state.setdefault("p4_q_input", SAMPLE_QUESTION)


def _is_unlocked(panel_id: str, results: dict) -> bool:
    """Strict sequential gate: P2 butuh P1, P3 butuh P2, P4 butuh P3."""
    if panel_id == "P1":
        return True
    if panel_id == "P2":
        return "P1" in results
    if panel_id == "P3":
        return ("P1" in results) and ("P2" in results)
    if panel_id == "P4":
        return ("P1" in results) and ("P2" in results) and ("P3" in results)
    return False


def _clear_downstream(from_panel: str) -> None:
    """Bersihkan hasil tahap setelahnya jika tahap awal dijalankan ulang agar tetap sinkron."""
    order = ["P1", "P2", "P3", "P4"]
    idx = order.index(from_panel)
    for pid in order[idx + 1:]:
        st.session_state["panel_results"].pop(pid, None)
    st.session_state["rag_synthesis"] = ""
    st.session_state["rag_citations"] = []
    st.session_state["rag_model_used"] = ""
    st.session_state["rag_auto_key"] = ""


def _render_model_card(m: dict) -> None:
    risk = m["risk_score"]
    r_col = "red" if risk >= 65 else ("amber" if risk >= 35 else "green")
    mode_col = "green" if "Live" in m["mode"] else "navy"
    st.markdown(
        f"""
<div class="bda-card">
  <div class="bda-card-title">Model {m['no']} · {m['member']} · {m['modality']}</div>
  <div style="font-size:0.98rem; font-weight:600; color:#111111; margin-bottom:8px;">
    {m['dataset']} — {m['model_name']}
  </div>
  <div style="margin-bottom:8px;">
    {badge(m['prediction'], r_col)}
    {badge(f"Conf {m['confidence']*100:.1f}%", 'navy')}
    {badge(f"Risk {risk:.1f}/100", r_col)}
    {badge(m['mode'], mode_col)}
  </div>
  <div class="bda-card-sub">{m['detail']}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def _ensure_auto_rag_synthesis(comp: dict) -> None:
    """Jalankan sintesis RAG Gemini 3.5 Flash-Lite otomatis begitu 4/4 panel selesai."""
    cache_key = f"{comp['completed_models']}|{comp['composite_risk']}|{comp['pillar_scores']}"
    if comp["completed_panels"] == 4 and st.session_state["rag_auto_key"] != cache_key:
        with st.spinner("Menyusun sintesis otomatis (FAISS + Gemini 3.5 Flash-Lite)..."):
            rag_assets = load_rag_assets()
            syn_text, syn_cits, used_llm, model_info = synthesize_fusion_report(rag_assets, comp)
            st.session_state["rag_synthesis"] = syn_text
            st.session_state["rag_citations"] = syn_cits
            st.session_state["rag_model_used"] = model_info if used_llm else f"Fallback ({model_info})"
            st.session_state["rag_auto_key"] = cache_key


def _render_live_final_fusion(results: dict) -> None:
    """Bagian Penggabungan Akhir yang LANGSUNG MUNCUL di bawah panel aktif."""
    st.markdown("<hr class='bda-divider' />", unsafe_allow_html=True)
    st.markdown("## Penggabungan Akhir · Late Fusion 4 Pilar (9/9 Model)")

    if not results:
        st.caption(
            "Skor gabungan akan muncul otomatis di sini mulai dari Panel 1 hingga seluruh 4 Panel (9 model) selesai."
        )
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(kpi_card("Panel 1 · Keamanan (35%)", "—", "Reza + Rafli · Menunggu"), unsafe_allow_html=True)
        with c2:
            st.markdown(kpi_card("Panel 2 · Struktur/TD (30%)", "—", "Rafli + Fahmud · Terkunci"), unsafe_allow_html=True)
        with c3:
            st.markdown(kpi_card("Panel 3 · Triase/Riset (20%)", "—", "Fahmud + Rafli + Reza · Terkunci"), unsafe_allow_html=True)
        with c4:
            st.markdown(kpi_card("Panel 4 · Web/DOM (15%)", "—", "Reza + Fahmud · Terkunci"), unsafe_allow_html=True)
        return

    comp = compute_composite_fusion(results)

    # Otomatis memicu sintesis RAG saat 4/4 panel selesai tanpa perlu klik tombol tambahan
    _ensure_auto_rag_synthesis(comp)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            kpi_card("Composite Risk Index", f"{comp['composite_risk']:.2f}", "Late Fusion berbobot 0–100", strong=True),
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            kpi_card("Health Score", f"{comp['health_score']:.2f}", "100 - Composite Risk"),
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            kpi_card("Model Aktif", f"{comp['completed_models']} / 9", f"{comp['completed_panels']} / 4 Panel selesai"),
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
<div class="bda-card-strong">
  <div class="bda-card-title">Status Rilis Terpadu</div>
  <div style="margin-top:8px;">{badge(comp['verdict'], comp['verdict_color'])}</div>
  <div class="bda-card-sub">Bobot 35% · 30% · 20% · 15%</div>
</div>
""",
            unsafe_allow_html=True,
        )

    col_chart, col_tbl = st.columns([1.15, 1.85])
    with col_chart:
        df_pillars = pd.DataFrame([
            {"Pilar": "P1 Keamanan (35%)", "Risk": comp["pillar_scores"]["P1"]},
            {"Pilar": "P2 Struktur/TD (30%)", "Risk": comp["pillar_scores"]["P2"]},
            {"Pilar": "P3 Triase/Riset (20%)", "Risk": comp["pillar_scores"]["P3"]},
            {"Pilar": "P4 Web/DOM (15%)", "Risk": comp["pillar_scores"]["P4"]},
        ])
        fig = px.bar(
            df_pillars,
            x="Pilar",
            y="Risk",
            text="Risk",
            color_discrete_sequence=["#18181B"],
            title="Profil Risiko 4 Pilar (0–100)",
        )
        fig.update_traces(texttemplate="%{text:.1f}", textposition="outside")
        fig.update_layout(**PLOTLY_LAYOUT, yaxis_range=[0, 108])
        st.plotly_chart(fig, use_container_width=True)

    with col_tbl:
        st.markdown("#### Matriks Hasil Model (Urutan Reza → Rafli → Fahmud)")
        st.dataframe(pd.DataFrame(comp["models_table"]), use_container_width=True, hide_index=True)

    if comp["completed_panels"] < 4:
        st.caption(
            f"Progres saat ini {comp['completed_panels']}/4 panel ({comp['completed_models']}/9 model). "
            "Selesaikan hingga Panel 4 agar sintesis otomatis Gemini 3.5 Flash-Lite & ekspor penuh aktif."
        )
    else:
        st.markdown("<hr class='bda-divider' />", unsafe_allow_html=True)
        h_left, h_right = st.columns([3, 1])
        with h_left:
            model_tag = st.session_state.get("rag_model_used", "gemini-3.5-flash-lite")
            st.markdown(f"### Sintesis & Rekomendasi AI {badge(model_tag, 'navy')}", unsafe_allow_html=True)
        with h_right:
            if st.button("Perbarui Sintesis", use_container_width=True):
                st.session_state["rag_auto_key"] = ""
                st.rerun()

        if st.session_state["rag_synthesis"]:
            st.markdown(st.session_state["rag_synthesis"])
            if st.session_state["rag_citations"]:
                with st.expander(f"Sitasi Bukti FAISS ({len(st.session_state['rag_citations'])} chunk)"):
                    for cit in st.session_state["rag_citations"]:
                        st.markdown(
                            citation_card(
                                cit["rank"],
                                cit["text"][:360],
                                cit["source_type"],
                                cit["score"],
                                cit["member"],
                                cit["modality"],
                            ),
                            unsafe_allow_html=True,
                        )

        st.markdown("<hr class='bda-divider' />", unsafe_allow_html=True)
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Unduh Laporan Terpadu (.md)",
                data=build_markdown_report(comp, st.session_state["rag_synthesis"]),
                file_name="Laporan_Audit_Terpadu_9Model_Kelompok1.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with d2:
            st.download_button(
                "Unduh Laporan Terpadu (.json)",
                data=build_json_report(comp, st.session_state["rag_synthesis"]),
                file_name="Laporan_Audit_Terpadu_9Model_Kelompok1.json",
                mime="application/json",
                use_container_width=True,
            )


def _run_quick_demo_sequential() -> None:
    """Jalankan P1 -> P2 -> P3 -> P4 secara berurutan untuk demo cepat."""
    p1 = run_panel1_security_fusion(SAMPLE_CODE_VULN)
    p2 = run_panel2_structure_debt_fusion(SAMPLE_METRICS)
    auto_ticket = build_auto_ticket_draft(p1, p2)
    p3 = run_panel3_triage_research_fusion(auto_ticket)
    p4 = run_panel4_web_dom_fusion(generate_sample_web_screenshot(), SAMPLE_HTML, SAMPLE_QUESTION)
    st.session_state["panel_results"] = {"P1": p1, "P2": p2, "P3": p3, "P4": p4}
    st.session_state["p3_ticket_input"] = auto_ticket
    st.session_state["active_panel"] = "P4"
    st.session_state["rag_auto_key"] = ""


_init_state()
results = st.session_state["panel_results"]

# Paksa active_panel kembali ke tahap terbuka terakhir jika belum memenuhi syarat urutan
if not _is_unlocked(st.session_state["active_panel"], results):
    for cand in ("P4", "P3", "P2", "P1"):
        if _is_unlocked(cand, results):
            st.session_state["active_panel"] = cand
            break

done_panels = len(results)
done_models = sum(len(v["models"]) for v in results.values())

# =============================================================================
# SIDEBAR — Navigator Berurutan Terkunci (P1 -> P2 -> P3 -> P4)
# =============================================================================
with st.sidebar:
    st.markdown("### Audit Terpadu 9 Model")
    st.caption("Kelompok 1 · Reza · Rafli · Fahmud")
    st.progress(done_models / 9.0, text=f"Progres: {done_panels}/4 Panel ({done_models}/9 Model)")
    st.markdown("<hr class='bda-divider' />", unsafe_allow_html=True)

    st.markdown('<div class="sidebar-header">Alur Berurutan (Wajib Urut)</div>', unsafe_allow_html=True)
    panel_nav = [
        ("P1", "01 · Keamanan (Reza + Rafli)"),
        ("P2", "02 · Struktur & TD (Rafli + Fahmud)"),
        ("P3", "03 · Triase & Riset (3 Anggota)"),
        ("P4", "04 · Web & DOM (Reza + Fahmud)"),
    ]
    for pid, label in panel_nav:
        unlocked = _is_unlocked(pid, results)
        if pid in results:
            status_txt = "[Selesai] "
        elif not unlocked:
            status_txt = "[Terkunci] "
        else:
            status_txt = ""
        btn_type = "primary" if st.session_state["active_panel"] == pid else "secondary"
        if st.button(
            f"{status_txt}{label}",
            key=f"nav_{pid}",
            use_container_width=True,
            type=btn_type,
            disabled=not unlocked,
        ):
            st.session_state["active_panel"] = pid
            st.rerun()

    st.markdown("<hr class='bda-divider' />", unsafe_allow_html=True)
    if st.button("Demo Cepat: Jalankan P1–P4 Urut", use_container_width=True, type="primary"):
        with st.spinner("Menjalankan Panel 1 → 2 → 3 → 4 secara berurutan..."):
            _run_quick_demo_sequential()
        st.rerun()

    if st.button("Reset Sesi Analisis", use_container_width=True):
        st.session_state["panel_results"] = {}
        st.session_state["rag_synthesis"] = ""
        st.session_state["rag_citations"] = []
        st.session_state["rag_auto_key"] = ""
        st.session_state["active_panel"] = "P1"
        st.rerun()


# =============================================================================
# MAIN TABS
# =============================================================================
tab_fusion, tab_spark, tab_rag = st.tabs([
    "Audit Gabungan 4 Panel (9/9 Model)",
    "PySpark Unified Analytics (9 Dataset)",
    "Unified RAG Assistant (Gemini 3.5 Flash-Lite)",
])

# -----------------------------------------------------------------------------
# TAB 1: AUDIT BERURUTAN 4 PANEL + PENGGABUNGAN AKHIR LANGSUNG MUNCUL
# -----------------------------------------------------------------------------
with tab_fusion:
    active = st.session_state["active_panel"]

    # ---------- PANEL 1: Reza (VDISC) + Rafli (MaleVis) ----------
    if active == "P1":
        st.markdown("## Panel 1 · Keamanan Kode & Biner (Bobot 35%)")
        st.caption(
            "Tahap pembuka: 1 input kode C/C++ diproses paralel oleh **Model 1 · Reza (Draper VDISC)** "
            "dan **Model 2 · Rafli (MaleVis via Auto Byte-Plot RGB)**."
        )

        col_in, col_opt = st.columns([3, 1.3])
        with col_in:
            code_in = st.text_area("Input Kode Sumber C/C++", value=st.session_state["p1_code_input"], height=165)
        with col_opt:
            st.markdown("**Gambar Biner (Opsional)**")
            custom_bin = st.file_uploader(
                "Override Byte-Plot (kosongkan untuk auto dari kode)",
                type=["png", "jpg", "jpeg"],
                key="p1_custom_img",
            )
            if st.button("Muat Sampel Kode Rentan", use_container_width=True):
                st.session_state["p1_code_input"] = SAMPLE_CODE_VULN
                st.rerun()

        if st.button("Jalankan Panel 1 (Reza + Rafli)", type="primary"):
            if not code_in.strip():
                st.warning("Masukkan potongan kode C/C++ terlebih dahulu.")
            else:
                st.session_state["p1_code_input"] = code_in
                with st.spinner("Menjalankan VDISC (Reza) & Byte-Plot MaleVis (Rafli)..."):
                    res_p1 = run_panel1_security_fusion(
                        code_in,
                        custom_image_bytes=custom_bin.read() if custom_bin else None,
                    )
                    st.session_state["panel_results"]["P1"] = res_p1
                    _clear_downstream("P1")
                st.rerun()

        if "P1" in results:
            p1 = results["P1"]
            c_left, c_right, c_img = st.columns([2, 2, 1.1])
            with c_left:
                _render_model_card(p1["models"][0])
            with c_right:
                _render_model_card(p1["models"][1])
            with c_img:
                st.image(p1["byteplot_image"], caption="Auto Byte-Plot RGB (224x224)", use_container_width=True)

            if st.button("Lanjut ke Panel 2 (Rafli + Fahmud) →", type="primary"):
                st.session_state["active_panel"] = "P2"
                st.rerun()

    # ---------- PANEL 2: Rafli (Unified Bug) + Fahmud (TD v2.0.1) ----------
    elif active == "P2":
        st.markdown("## Panel 2 · Struktur Modul & Technical Debt (Bobot 30%)")
        st.caption(
            "1 form metrik kualitas kode diproses oleh **Model 3 · Rafli (Unified Bug v1.2)** "
            "lalu diteruskan ke **Model 4 · Fahmud (Technical Debt v2.0.1, Thr=0.57)**."
        )

        p2_unlocked = _is_unlocked("P2", results)
        if not p2_unlocked:
            st.markdown(
                lock_notice(
                    "Panel 2 Terkunci",
                    "Proses ke-2 tidak dapat dijalankan sebelum Panel 1 (Reza + Rafli) selesai dijalankan.",
                ),
                unsafe_allow_html=True,
            )
            if st.button("Kembali ke Panel 1"):
                st.session_state["active_panel"] = "P1"
                st.rerun()
        else:
            c1, c2, c3, c4, c5 = st.columns(5)
            with c1:
                loc = st.number_input("LOC (Baris Kode)", 10.0, 20000.0, SAMPLE_METRICS["loc"])
                crit = st.number_input("Critical Violations", 0.0, 200.0, SAMPLE_METRICS["critical_violations"])
            with c2:
                cc = st.number_input("Cyclomatic Complexity", 1.0, 200.0, SAMPLE_METRICS["cyclomatic_complexity"])
                major = st.number_input("Major Violations", 0.0, 500.0, SAMPLE_METRICS["major_violations"])
            with c3:
                wmc = st.number_input("WMC (Weighted Methods)", 1.0, 300.0, SAMPLE_METRICS["wmc"])
                debt = st.number_input("SQALE Debt (menit)", 0.0, 5000.0, SAMPLE_METRICS["sqale_debt_min"])
            with c4:
                cbo = st.number_input("CBO (Coupling)", 0.0, 100.0, SAMPLE_METRICS["cbo"])
                smells = st.number_input("Code Smells", 0.0, 500.0, SAMPLE_METRICS["code_smells"])
            with c5:
                lcom = st.slider("LCOM (Cohesion)", 0.0, 1.0, float(SAMPLE_METRICS["lcom"]))
                churn = st.number_input("Commit Churn Lines", 0.0, 5000.0, SAMPLE_METRICS["churn_lines"])

            if st.button("Jalankan Panel 2 (Rafli + Fahmud)", type="primary"):
                metrics_in = {
                    "loc": loc, "cyclomatic_complexity": cc, "wmc": wmc, "cbo": cbo, "lcom": lcom,
                    "critical_violations": crit, "major_violations": major, "sqale_debt_min": debt,
                    "code_smells": smells, "churn_lines": churn,
                }
                with st.spinner("Menjalankan Unified Bug (Rafli) & Technical Debt v2.0.1 (Fahmud)..."):
                    res_p2 = run_panel2_structure_debt_fusion(metrics_in)
                    st.session_state["panel_results"]["P2"] = res_p2
                    _clear_downstream("P2")
                    st.session_state["p3_ticket_input"] = build_auto_ticket_draft(results.get("P1"), res_p2)
                st.rerun()

            if "P2" in results:
                p2 = results["P2"]
                col_a, col_b = st.columns(2)
                with col_a:
                    _render_model_card(p2["models"][0])
                with col_b:
                    _render_model_card(p2["models"][1])

                if st.button("Lanjut ke Panel 3 (Fahmud + Rafli + Reza) →", type="primary"):
                    st.session_state["active_panel"] = "P3"
                    st.rerun()

    # ---------- PANEL 3: Fahmud + Rafli + Reza (3 Model Paralel) ----------
    elif active == "P3":
        st.markdown("## Panel 3 · Triase Tiket, Eskalasi & Riset Solusi (Bobot 20%)")
        st.caption(
            "1 teks tiket (otomatis dari temuan Panel 1–2) diproses paralel oleh **3 anggota sekaligus**: "
            "**Model 5 · Fahmud (Ticket Tagger)**, **Model 6 · Rafli (Issue Text)**, dan **Model 7 · Reza (arXiv WideMLP)**."
        )

        p3_unlocked = _is_unlocked("P3", results)
        if not p3_unlocked:
            st.markdown(
                lock_notice(
                    "Panel 3 Terkunci",
                    "Proses ke-3 tidak dapat dijalankan sebelum Panel 1 dan Panel 2 selesai dijalankan.",
                ),
                unsafe_allow_html=True,
            )
            if st.button("Kembali ke Panel 2"):
                st.session_state["active_panel"] = "P2"
                st.rerun()
        else:
            default_ticket = st.session_state["p3_ticket_input"] or build_auto_ticket_draft(
                results.get("P1"), results.get("P2")
            )
            ticket_in = st.text_area(
                "Judul & Deskripsi Tiket / Isu (Otomatis dari Panel 1–2, dapat disunting)",
                value=default_ticket,
                height=130,
            )

            c_b1, c_b2 = st.columns([2, 1])
            with c_b1:
                run_p3 = st.button("Jalankan Panel 3 (Fahmud + Rafli + Reza)", type="primary")
            with c_b2:
                if st.button("Rakit Ulang Draf dari P1–P2", use_container_width=True):
                    st.session_state["p3_ticket_input"] = build_auto_ticket_draft(
                        results.get("P1"), results.get("P2")
                    )
                    st.rerun()

            if run_p3:
                if not ticket_in.strip():
                    st.warning("Masukkan teks tiket/isu terlebih dahulu.")
                else:
                    st.session_state["p3_ticket_input"] = ticket_in
                    with st.spinner("Menjalankan 3 model paralel (Fahmud + Rafli + Reza)..."):
                        res_p3 = run_panel3_triage_research_fusion(ticket_in)
                        st.session_state["panel_results"]["P3"] = res_p3
                        _clear_downstream("P3")
                    st.rerun()

            if "P3" in results:
                p3 = results["P3"]
                c1, c2, c3 = st.columns(3)
                with c1:
                    _render_model_card(p3["models"][0])
                with c2:
                    _render_model_card(p3["models"][1])
                with c3:
                    _render_model_card(p3["models"][2])

                if st.button("Lanjut ke Panel 4 (Reza + Fahmud) →", type="primary"):
                    st.session_state["active_panel"] = "P4"
                    st.rerun()

    # ---------- PANEL 4: Reza (WebScreenshots) + Fahmud (WebSRC QA) ----------
    elif active == "P4":
        st.markdown("## Panel 4 · Visual Web & Verifikasi DOM (Bobot 15%)")
        st.caption(
            "Tahap akhir input: 1 screenshot web + potongan HTML diproses oleh **Model 8 · Reza (WebScreenshots ConvNeXt-Tiny)** "
            "dan **Model 9 · Fahmud (WebSRC V-PLM++)**, lalu Penggabungan Akhir langsung tersintesis di bawah."
        )

        p4_unlocked = _is_unlocked("P4", results)
        if not p4_unlocked:
            st.markdown(
                lock_notice(
                    "Panel 4 Terkunci",
                    "Proses ke-4 tidak dapat dijalankan sebelum Panel 1, Panel 2, dan Panel 3 selesai dijalankan.",
                ),
                unsafe_allow_html=True,
            )
            if st.button("Kembali ke Panel 3"):
                st.session_state["active_panel"] = "P3"
                st.rerun()
        else:
            col_img, col_dom = st.columns([1.2, 1.8])
            with col_img:
                web_file = st.file_uploader(
                    "Unggah Screenshot Web (.png / .jpg) — kosongkan untuk sampel otomatis",
                    type=["png", "jpg", "jpeg", "webp"],
                    key="p4_web_upload",
                )
                preview_bytes = web_file.read() if web_file else generate_sample_web_screenshot()
                st.image(preview_bytes, caption="Pratinjau Screenshot Input", use_container_width=True)
            with col_dom:
                html_in = st.text_area("Potongan HTML / DOM Halaman Web", value=st.session_state["p4_html_input"], height=130)
                q_in = st.text_input("Pertanyaan Verifikasi Elemen Web (WebSRC QA)", value=st.session_state["p4_q_input"])

            if st.button("Jalankan Panel 4 (Reza + Fahmud) & Finalisasi", type="primary"):
                st.session_state["p4_html_input"] = html_in
                st.session_state["p4_q_input"] = q_in
                with st.spinner("Menjalankan WebScreenshots (Reza) & WebSRC V-PLM++ (Fahmud)..."):
                    res_p4 = run_panel4_web_dom_fusion(preview_bytes, html_in, q_in)
                    st.session_state["panel_results"]["P4"] = res_p4
                    st.session_state["rag_auto_key"] = ""
                st.rerun()

            if "P4" in results:
                p4 = results["P4"]
                c1, c2 = st.columns(2)
                with c1:
                    _render_model_card(p4["models"][0])
                with c2:
                    _render_model_card(p4["models"][1])

    # ---------- PENGGABUNGAN AKHIR SELALU LANGSUNG MUNCUL DI BAWAH ----------
    _render_live_final_fusion(st.session_state["panel_results"])


# -----------------------------------------------------------------------------
# TAB 2: PYSPARK UNIFIED ANALYTICS (9 DATASET)
# -----------------------------------------------------------------------------
with tab_spark:
    st.markdown("## PySpark Unified Analytics (9 Dataset Terstandar)")
    with st.spinner("Memuat 9 file Parquet terstandar..."):
        spark_data = load_unified_analytics()

    if not spark_data["available"]:
        st.warning("Folder `rag_store/pyspark_unified/` tidak ditemukan atau belum berisi file `.parquet`.")
    else:
        s_df = spark_data["summary_by_dataset"]
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(kpi_card("Engine Aktif", spark_data["engine"].split()[0], spark_data["engine"]), unsafe_allow_html=True)
        with c2:
            st.markdown(kpi_card("Total Baris Unified", f"{spark_data['total_rows']:,}", "Skema 11 kolom Parquet"), unsafe_allow_html=True)
        with c3:
            st.markdown(kpi_card("Jumlah Dataset", f"{len(s_df)} / 9", f"{spark_data['num_files']} file Parquet"), unsafe_allow_html=True)
        with c4:
            avg_acc = float(s_df["accuracy_pct"].mean()) if not s_df.empty else 0.0
            st.markdown(kpi_card("Rata-Rata Skor", f"{avg_acc:.2f}%", "Termasuk WebSRC F1 78.20%"), unsafe_allow_html=True)

        st.dataframe(s_df, use_container_width=True, hide_index=True)

        if not s_df.empty:
            s_plot = s_df.copy()
            s_plot["label"] = s_plot["member_name"] + " · " + s_plot["platform_domain"]
            fig_sp = px.bar(
                s_plot,
                x="label",
                y="accuracy_pct",
                color="member_name",
                text="accuracy_pct",
                labels={"label": "Dataset (9 Model)", "accuracy_pct": "Skor Evaluasi (%)", "member_name": "Anggota"},
                color_discrete_sequence=PLOTLY_PALETTE,
                title="Perbandingan Performa 9 Dataset Kelompok 1",
            )
            fig_sp.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
            fig_sp.update_layout(**PLOTLY_LAYOUT, yaxis_range=[0, 108])
            st.plotly_chart(fig_sp, use_container_width=True)


# -----------------------------------------------------------------------------
# TAB 3: UNIFIED RAG ASSISTANT (FAISS + GEMINI 3.5 FLASH-LITE)
# -----------------------------------------------------------------------------
with tab_rag:
    st.markdown("## Unified RAG Assistant (FAISS + Gemini 3.5 Flash-Lite)")
    rag_assets = load_rag_assets()

    f1, f2, f3 = st.columns([2, 2, 1])
    with f1:
        f_member = st.selectbox("Filter Anggota", ["Semua", "Reza", "Rafli", "Fahmud"])
    with f2:
        f_mod = st.selectbox("Filter Modalitas", ["Semua", "Text", "Document", "Image"])
    with f3:
        top_k = st.slider("Top-K", 3, 10, 6)

    if not rag_assets.ready:
        st.warning(f"Aset FAISS RAG belum siap: {rag_assets.error}")
    else:
        st.caption(
            f"Indeks FAISS aktif: **{rag_assets.total_chunks:,} chunks** · "
            f"LLM utama: `gemini-3.5-flash-lite` · "
            f"Embedding: `{rag_assets.manifest.get('embedding_model', 'MiniLM-L12-v2')}`"
        )

        for msg in st.session_state["chat_messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("citations"):
                    with st.expander(f"Sumber FAISS ({len(msg['citations'])} chunk)"):
                        for cit in msg["citations"]:
                            st.markdown(
                                citation_card(cit["rank"], cit["text"][:360], cit["source_type"], cit["score"], cit["member"], cit["modality"]),
                                unsafe_allow_html=True,
                            )

        user_q = st.chat_input("Tanya tentang 9 model, metrik evaluasi, atau hasil sesi analisis 4 panel aktif...")
        if user_q:
            st.session_state["chat_messages"].append({"role": "user", "content": user_q})
            with st.chat_message("user"):
                st.markdown(user_q)

            active_session_ctx = ""
            if st.session_state["panel_results"]:
                comp_now = compute_composite_fusion(st.session_state["panel_results"])
                active_session_ctx = build_markdown_report(comp_now)

            with st.spinner("Mencari bukti di FAISS & menghasilkan jawaban (Gemini 3.5 Flash-Lite)..."):
                hits = search_faiss(rag_assets, user_q, top_k=top_k, filter_member=f_member, filter_modality=f_mod)
                ans, used_llm, model_info = generate_rag_answer(user_q, hits, session_context=active_session_ctx)

            with st.chat_message("assistant"):
                if used_llm:
                    st.caption(f"Dijawab oleh `{model_info}`")
                st.markdown(ans)
                if hits:
                    with st.expander(f"Sumber FAISS ({len(hits)} chunk)"):
                        for cit in hits:
                            st.markdown(
                                citation_card(cit["rank"], cit["text"][:360], cit["source_type"], cit["score"], cit["member"], cit["modality"]),
                                unsafe_allow_html=True,
                            )
            st.session_state["chat_messages"].append({"role": "assistant", "content": ans, "citations": hits})