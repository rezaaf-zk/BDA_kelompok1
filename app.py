# app.py
"""
Audit Terpadu 9 Model — Kelompok 1 BDA (Reza · Rafli · Fahmud)
Mode 4 Panel Analisis Gabungan (1 Input -> 2 s.d. 3 Model Paralel, 9/9 Model Terpakai),
Late Fusion 4 Pilar, PySpark Unified Analytics (9 Dataset), & Unified RAG Assistant (FAISS + Gemini).
Akses langsung tanpa auth login.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from ui_theme import inject_css, kpi_card, badge, citation_card, PLOTLY_LAYOUT, PLOTLY_PALETTE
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
    st.session_state.setdefault("chat_messages", [])
    st.session_state.setdefault("p1_code_input", SAMPLE_CODE_VULN)
    st.session_state.setdefault("p3_ticket_input", "")
    st.session_state.setdefault("p4_html_input", SAMPLE_HTML)
    st.session_state.setdefault("p4_q_input", SAMPLE_QUESTION)


def _render_model_card(m: dict) -> None:
    risk = m["risk_score"]
    r_col = "red" if risk >= 65 else ("amber" if risk >= 35 else "green")
    mode_col = "green" if "Live" in m["mode"] else "amber"
    st.markdown(
        f"""
<div class="bda-card">
  <div class="bda-card-title">Model {m['no']} · {m['member']} · {m['modality']}</div>
  <div style="font-size:1.05rem; font-weight:700; color:#0F172A; margin-bottom:6px;">
    {m['dataset']} — {m['model_name']}
  </div>
  <div style="margin-bottom:8px;">
    {badge(m['prediction'], r_col)}
    &nbsp;{badge(f"Conf: {m['confidence']*100:.1f}%", 'navy')}
    &nbsp;{badge(f"Risk: {risk:.1f}/100", r_col)}
    &nbsp;{badge(m['mode'], mode_col)}
  </div>
  <div class="bda-card-sub">{m['detail']}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def _run_quick_demo_all() -> None:
    p1 = run_panel1_security_fusion(SAMPLE_CODE_VULN)
    p2 = run_panel2_structure_debt_fusion(SAMPLE_METRICS)
    auto_ticket = build_auto_ticket_draft(p1, p2)
    p3 = run_panel3_triage_research_fusion(auto_ticket)
    p4 = run_panel4_web_dom_fusion(generate_sample_web_screenshot(), SAMPLE_HTML, SAMPLE_QUESTION)
    st.session_state["panel_results"] = {"P1": p1, "P2": p2, "P3": p3, "P4": p4}
    st.session_state["p3_ticket_input"] = auto_ticket
    st.session_state["active_panel"] = "FINAL"
    st.session_state["rag_synthesis"] = ""


_init_state()
results = st.session_state["panel_results"]
done_panels = len(results)
done_models = sum(len(v["models"]) for v in results.values())

with st.sidebar:
    st.markdown("### Audit Terpadu 9 Model")
    st.caption("Kelompok 1 · Reza · Rafli · Fahmud")
    st.progress(done_models / 9.0, text=f"Progres: {done_panels}/4 Panel ({done_models}/9 Model)")
    st.markdown("<hr class='bda-divider' />", unsafe_allow_html=True)

    st.markdown('<div class="sidebar-header">Panel Analisis Gabungan</div>', unsafe_allow_html=True)
    panel_nav = [
        ("P1", "01 · Keamanan Kode & Biner (Reza + Rafli)"),
        ("P2", "02 · Struktur & Tech Debt (Rafli + Fahmud)"),
        ("P3", "03 · Triase, Eskalasi & Riset (3 Anggota)"),
        ("P4", "04 · Visual Web & DOM QA (Reza + Fahmud)"),
        ("FINAL", "05 · Penggabungan Akhir (Late Fusion + RAG)"),
    ]
    for pid, label in panel_nav:
        prefix = "[Selesai] " if pid in results else ""
        btn_type = "primary" if st.session_state["active_panel"] == pid else "secondary"
        if st.button(f"{prefix}{label}", key=f"nav_{pid}", use_container_width=True, type=btn_type):
            st.session_state["active_panel"] = pid
            st.rerun()

    st.markdown("<hr class='bda-divider' />", unsafe_allow_html=True)
    if st.button("Demo Cepat: Jalankan Semua (9 Model)", use_container_width=True, type="primary"):
        with st.spinner("Menjalankan 4 Panel Gabungan (9/9 Model)..."):
            _run_quick_demo_all()
        st.rerun()

    if st.button("Reset Sesi Analisis", use_container_width=True):
        st.session_state["panel_results"] = {}
        st.session_state["rag_synthesis"] = ""
        st.session_state["rag_citations"] = []
        st.session_state["active_panel"] = "P1"
        st.rerun()


tab_fusion, tab_spark, tab_rag = st.tabs([
    "Analisis Gabungan 4 Panel (9/9 Model)",
    "PySpark Unified Analytics (9 Dataset)",
    "Unified RAG Assistant (FAISS + Gemini)",
])

with tab_fusion:
    active = st.session_state["active_panel"]

    if active == "P1":
        st.markdown("## Panel 1 · Keamanan Kode & Biner (Bobot 35%)")
        st.caption(
            "1 Input Kode C/C++ langsung dianalisis paralel oleh 2 model lintas anggota: "
            "**Model 1 · Reza (Draper VDISC 1D-CNN+RF)** dan **Model 2 · Rafli (MaleVis via Auto Byte-Plot RGB)**."
        )

        col_in, col_opt = st.columns([3, 1.3])
        with col_in:
            code_in = st.text_area("Input Kode Sumber C/C++", value=st.session_state["p1_code_input"], height=170)
        with col_opt:
            st.markdown("**Opsi Gambar Biner (Opsional)**")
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
                with st.spinner("Menjalankan VDISC (Reza) & konversi Byte-Plot ke MaleVis (Rafli)..."):
                    res_p1 = run_panel1_security_fusion(
                        code_in,
                        custom_image_bytes=custom_bin.read() if custom_bin else None,
                    )
                    st.session_state["panel_results"]["P1"] = res_p1
                    st.session_state["rag_synthesis"] = ""
                st.success("Panel 1 selesai (2/9 model aktif).")

        if "P1" in st.session_state["panel_results"]:
            p1 = st.session_state["panel_results"]["P1"]
            st.markdown("<hr class='bda-divider' />", unsafe_allow_html=True)
            c_left, c_right, c_img = st.columns([2, 2, 1.1])
            with c_left:
                _render_model_card(p1["models"][0])
            with c_right:
                _render_model_card(p1["models"][1])
            with c_img:
                st.image(p1["byteplot_image"], caption="Auto Byte-Plot RGB (224x224) -> MaleVis", use_container_width=True)

            if st.button("Lanjut ke Panel 2 (Rafli + Fahmud) ->"):
                st.session_state["active_panel"] = "P2"
                st.rerun()

    elif active == "P2":
        st.markdown("## Panel 2 · Struktur Modul & Technical Debt (Bobot 30%)")
        st.caption(
            "1 Form Metrik Kualitas Kode langsung dianalisis oleh 2 model: "
            "**Model 3 · Rafli (Unified Bug v1.2)** diteruskan konteks risikonya ke **Model 4 · Fahmud (Technical Debt v2.0.1, Thr=0.57)**."
        )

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
                st.session_state["p3_ticket_input"] = build_auto_ticket_draft(
                    st.session_state["panel_results"].get("P1"), res_p2
                )
                st.session_state["rag_synthesis"] = ""
            st.success("Panel 2 selesai & draf tiket otomatis untuk Panel 3 telah disusun.")

        if "P2" in st.session_state["panel_results"]:
            p2 = st.session_state["panel_results"]["P2"]
            st.markdown("<hr class='bda-divider' />", unsafe_allow_html=True)
            col_a, col_b = st.columns(2)
            with col_a:
                _render_model_card(p2["models"][0])
            with col_b:
                _render_model_card(p2["models"][1])

            if st.button("Lanjut ke Panel 3 (Fahmud + Rafli + Reza) ->"):
                st.session_state["active_panel"] = "P3"
                st.rerun()

    elif active == "P3":
        st.markdown("## Panel 3 · Triase Tiket, Eskalasi & Riset Solusi (Bobot 20%)")
        st.caption(
            "1 Teks Laporan Isu langsung diproses paralel oleh **3 model milik 3 anggota sekaligus**: "
            "**Model 5 · Fahmud (Ticket Tagger)**, **Model 6 · Rafli (Issue Text)**, dan **Model 7 · Reza (arXiv 11-Class WideMLP)**."
        )

        default_ticket = st.session_state["p3_ticket_input"] or build_auto_ticket_draft(
            st.session_state["panel_results"].get("P1"),
            st.session_state["panel_results"].get("P2"),
        )
        ticket_in = st.text_area(
            "Judul & Deskripsi Tiket / Isu (Otomatis dari Panel 1–2 atau ketik manual)",
            value=default_ticket,
            height=135,
        )

        c_b1, c_b2 = st.columns([2, 1])
        with c_b1:
            run_p3 = st.button("Jalankan Panel 3 (Fahmud + Rafli + Reza)", type="primary")
        with c_b2:
            if st.button("Auto-Rakit dari Panel 1–2", use_container_width=True):
                st.session_state["p3_ticket_input"] = build_auto_ticket_draft(
                    st.session_state["panel_results"].get("P1"),
                    st.session_state["panel_results"].get("P2"),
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
                    st.session_state["rag_synthesis"] = ""
                st.success("Panel 3 selesai — ketiga anggota menghasilkan prediksi serentak dari 1 input.")

        if "P3" in st.session_state["panel_results"]:
            p3 = st.session_state["panel_results"]["P3"]
            st.markdown("<hr class='bda-divider' />", unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            with c1:
                _render_model_card(p3["models"][0])
            with c2:
                _render_model_card(p3["models"][1])
            with c3:
                _render_model_card(p3["models"][2])

            if st.button("Lanjut ke Panel 4 (Reza + Fahmud) ->"):
                st.session_state["active_panel"] = "P4"
                st.rerun()

    elif active == "P4":
        st.markdown("## Panel 4 · Visual Web & Verifikasi DOM (Bobot 15%)")
        st.caption(
            "1 Screenshot Halaman Web + potongan HTML dianalisis bersamaan oleh 2 model: "
            "**Model 8 · Reza (WebScreenshots ConvNeXt-Tiny)** dan **Model 9 · Fahmud (WebSRC Spatial-CrossModal V-PLM++)**."
        )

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

        if st.button("Jalankan Panel 4 (Reza + Fahmud)", type="primary"):
            st.session_state["p4_html_input"] = html_in
            st.session_state["p4_q_input"] = q_in
            with st.spinner("Menjalankan WebScreenshots (Reza) & WebSRC V-PLM++ (Fahmud)..."):
                res_p4 = run_panel4_web_dom_fusion(preview_bytes, html_in, q_in)
                st.session_state["panel_results"]["P4"] = res_p4
                st.session_state["rag_synthesis"] = ""
            st.success("Panel 4 selesai (9/9 model siap digabung di Panel Akhir).")

        if "P4" in st.session_state["panel_results"]:
            p4 = st.session_state["panel_results"]["P4"]
            st.markdown("<hr class='bda-divider' />", unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                _render_model_card(p4["models"][0])
            with c2:
                _render_model_card(p4["models"][1])

            if st.button("Lihat Penggabungan Akhir (Late Fusion + RAG) ->", type="primary"):
                st.session_state["active_panel"] = "FINAL"
                st.rerun()

    else:
        st.markdown("## Penggabungan Akhir · Late Fusion 4 Pilar & Rekomendasi AI")
        if not results:
            st.info("Belum ada panel yang dijalankan. Jalankan Panel 1–4 atau klik **Demo Cepat** di sidebar.")
        else:
            comp = compute_composite_fusion(results)

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                st.markdown(kpi_card("Composite Risk Index", f"{comp['composite_risk']:.2f}", "Skala 0–100 (makin kecil makin baik)"), unsafe_allow_html=True)
            with k2:
                st.markdown(kpi_card("Health Score", f"{comp['health_score']:.2f}", "100 - Composite Risk"), unsafe_allow_html=True)
            with k3:
                st.markdown(kpi_card("Model Terpakai", f"{comp['completed_models']} / 9", f"{comp['completed_panels']} / 4 Panel selesai"), unsafe_allow_html=True)
            with k4:
                st.markdown(
                    f"""
<div class="bda-card">
  <div class="bda-card-title">Keputusan Rilis Terpadu</div>
  <div style="margin-top:8px;">{badge(comp['verdict'], comp['verdict_color'])}</div>
  <div class="bda-card-sub">Late Fusion 35/30/20/15%</div>
</div>
""",
                    unsafe_allow_html=True,
                )

            col_chart, col_tbl = st.columns([1.2, 1.8])
            with col_chart:
                df_pillars = pd.DataFrame([
                    {"Pilar": "P1 Keamanan (35%)", "Risk": comp["pillar_scores"]["P1"]},
                    {"Pilar": "P2 Struktur/TD (30%)", "Risk": comp["pillar_scores"]["P2"]},
                    {"Pilar": "P3 Triase/Riset (20%)", "Risk": comp["pillar_scores"]["P3"]},
                    {"Pilar": "P4 Web/DOM (15%)", "Risk": comp["pillar_scores"]["P4"]},
                ])
                fig = px.bar(
                    df_pillars, x="Pilar", y="Risk",
                    color_discrete_sequence=["#1E3A5F"],
                    title="Profil Risiko 4 Pilar (0–100)",
                )
                fig.update_layout(**PLOTLY_LAYOUT, yaxis_range=[0, 100])
                st.plotly_chart(fig, use_container_width=True)

            with col_tbl:
                st.markdown("#### Matriks Hasil 9 Model (Reza · Rafli · Fahmud)")
                st.dataframe(pd.DataFrame(comp["models_table"]), use_container_width=True, hide_index=True)

            st.markdown("<hr class='bda-divider' />", unsafe_allow_html=True)
            st.markdown("### Sintesis & Rekomendasi Perbaikan AI (Unified RAG)")
            if st.button("Hasilkan Sintesis RAG (FAISS + Gemini)", type="primary"):
                with st.spinner("Mencari bukti FAISS & menyusun rekomendasi AI..."):
                    rag_assets = load_rag_assets()
                    syn_text, syn_cits, _ = synthesize_fusion_report(rag_assets, comp)
                    st.session_state["rag_synthesis"] = syn_text
                    st.session_state["rag_citations"] = syn_cits

            if st.session_state["rag_synthesis"]:
                st.markdown(st.session_state["rag_synthesis"])
                if st.session_state["rag_citations"]:
                    with st.expander(f"Sitasi Bukti FAISS ({len(st.session_state['rag_citations'])} chunk)"):
                        for cit in st.session_state["rag_citations"]:
                            st.markdown(
                                citation_card(cit["rank"], cit["text"][:360], cit["source_type"], cit["score"], cit["member"], cit["modality"]),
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
            st.markdown(kpi_card("Rata-Rata Skor Evaluasi", f"{avg_acc:.2f}%", "Termasuk WebSRC F1 78.20%"), unsafe_allow_html=True)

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
                title="Perbandingan Performa 9 Dataset Kelompok 1 (PySpark Single-Load)",
            )
            fig_sp.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
            fig_sp.update_layout(**PLOTLY_LAYOUT, yaxis_range=[0, 108])
            st.plotly_chart(fig_sp, use_container_width=True)

with tab_rag:
    st.markdown("## Unified RAG Assistant (FAISS + Gemini)")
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
        st.caption(f"Indeks FAISS aktif: **{rag_assets.total_chunks:,} chunks** · Model embedding: `{rag_assets.manifest.get('embedding_model', 'MiniLM-L12-v2')}`")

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

            with st.spinner("Mencari bukti di FAISS & menghasilkan jawaban..."):
                hits = search_faiss(rag_assets, user_q, top_k=top_k, filter_member=f_member, filter_modality=f_mod)
                ans, _, _ = generate_rag_answer(user_q, hits, session_context=active_session_ctx)

            with st.chat_message("assistant"):
                st.markdown(ans)
                if hits:
                    with st.expander(f"Sumber FAISS ({len(hits)} chunk)"):
                        for cit in hits:
                            st.markdown(
                                citation_card(cit["rank"], cit["text"][:360], cit["source_type"], cit["score"], cit["member"], cit["modality"]),
                                unsafe_allow_html=True,
                            )
            st.session_state["chat_messages"].append({"role": "assistant", "content": ans, "citations": hits})