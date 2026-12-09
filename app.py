# app.py
"""Kelompok 1 BDA — Analytics Portal
Main Streamlit entry point. 4-page sidebar navigation.
"""
from __future__ import annotations
import sys
import os
from pathlib import Path

import streamlit as st

# Ensure src/ is on path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

from ui_theme import inject_css, kpi_card, badge, citation_card, PLOTLY_LAYOUT, PLOTLY_PALETTE
from auth import require_login, logout_button
from pyspark_engine import load_spark_data
from rag_engine import load_rag_assets, retrieve, generate_answer
from inference_engine import (
    infer_reza_text, infer_reza_document, infer_reza_image,
    infer_rafli_text, infer_rafli_document, infer_rafli_image,
    get_rafli_image_meta,
    infer_fahmud_text, infer_fahmud_document, infer_fahmud_image,
    get_fahmud_image_meta,
)

# --- Page config ---
st.set_page_config(
    page_title="Kelompok 1 BDA",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()
require_login()
logout_button()

# --- Sidebar navigation ---
with st.sidebar:
    st.markdown('<div class="sidebar-header">Navigasi</div>', unsafe_allow_html=True)
    page = st.radio(
        "Halaman",
        [
            "Ringkasan Eksekutif & PySpark BDA",
            "Live Inference (9 Model AI)",
            "Unified RAG Assistant",
            "Status Sistem & Katalog Model",
        ],
        label_visibility="collapsed",
    )

# =============================================================================
# PAGE 1: Ringkasan Eksekutif & PySpark BDA
# =============================================================================
if page == "Ringkasan Eksekutif & PySpark BDA":
    st.markdown("## Ringkasan Eksekutif & PySpark BDA")
    st.markdown("<hr class='bda-divider' />", unsafe_allow_html=True)

    # Load assets
    with st.spinner("Memuat data PySpark..."):
        spark_res = load_spark_data()

    # RAG hanya untuk total_chunks di KPI — load ringan saja (tanpa embedder)
    rag_chunks_count = 0
    rag_ready = False
    try:
        from pathlib import Path as _P
        if _P(CHUNKS_PATH).exists():
            import pandas as _pd2
            rag_chunks_count = len(_pd2.read_parquet(CHUNKS_PATH))
            rag_ready = True
    except Exception:
        pass

    # --- KPI Cards ---
    c1, c2, c3, c4 = st.columns(4)
    engine_badge = badge(spark_res.engine.upper(), "green" if spark_res.engine == "pyspark" else "amber")
    with c1:
        st.markdown(
            kpi_card("Engine Status", spark_res.engine.upper(),
                     "PySpark aktif" if spark_res.engine == "pyspark" else spark_res.engine),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            kpi_card("Total Unified Records", f"{spark_res.total_records:,}",
                     "9 dataset terintegrasi"),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            kpi_card("Dataset Terintegrasi", "9 / 9", "Reza 3 · Rafli 3 · Fahmud 3"),
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            kpi_card("Total Chunks RAG", f"{rag_chunks_count:,}",
                     "FAISS IndexFlatIP" if rag_ready else "RAG belum dimuat"),
            unsafe_allow_html=True,
        )

    if spark_res.engine == "unavailable":
        st.warning(f"Data tidak tersedia: {spark_res.error}")
    else:
        # --- Aggregation table with filters ---
        st.markdown("### Ringkasan per Member & Modality")
        if spark_res.df_summary is not None and not spark_res.df_summary.empty:
            members = ["Semua"] + sorted(spark_res.df_summary["member_name"].dropna().unique().tolist())
            modalities = ["Semua"] + sorted(spark_res.df_summary["modality"].dropna().unique().tolist())
            fc1, fc2 = st.columns(2)
            with fc1:
                sel_member = st.selectbox("Filter Member", members, key="p1_member")
            with fc2:
                sel_modality = st.selectbox("Filter Modality", modalities, key="p1_modality")

            df_sum = spark_res.df_summary.copy()
            if sel_member != "Semua":
                df_sum = df_sum[df_sum["member_name"] == sel_member]
            if sel_modality != "Semua":
                df_sum = df_sum[df_sum["modality"] == sel_modality]

            # Format accuracy_pct: NaN -> "N/A (Unsupervised)"
            df_display = df_sum.copy()
            df_display["accuracy_pct"] = df_display["accuracy_pct"].apply(
                lambda v: "N/A (Unsupervised)" if pd.isna(v) else f"{v:.2f}%"
            )
            st.dataframe(df_display, use_container_width=True, hide_index=True)

        # --- Plotly charts ---
        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown("#### Rata-rata Confidence per Modality")
            if spark_res.df_summary is not None and not spark_res.df_summary.empty:
                df_conf = spark_res.df_summary.dropna(subset=["avg_confidence"])
                if not df_conf.empty:
                    fig = px.bar(
                        df_conf,
                        x="modality",
                        y="avg_confidence",
                        color="member_name",
                        barmode="group",
                        labels={"avg_confidence": "Avg Confidence", "modality": "Modality", "member_name": "Member"},
                        color_discrete_sequence=PLOTLY_PALETTE,
                    )
                    fig.update_layout(**PLOTLY_LAYOUT)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Data confidence tidak tersedia.")

        with col_b:
            st.markdown("#### Distribusi Record per Risk/Priority")
            if spark_res.df_risk_dist is not None and not spark_res.df_risk_dist.empty:
                df_risk = spark_res.df_risk_dist.dropna(subset=["risk_or_priority"])
                if not df_risk.empty:
                    fig2 = px.bar(
                        df_risk.groupby("risk_or_priority")["count"].sum().reset_index(),
                        x="risk_or_priority",
                        y="count",
                        labels={"risk_or_priority": "Risk/Priority", "count": "Jumlah Record"},
                        color="risk_or_priority",
                        color_discrete_sequence=PLOTLY_PALETTE,
                    )
                    fig2.update_layout(**PLOTLY_LAYOUT, showlegend=False)
                    st.plotly_chart(fig2, use_container_width=True)
                else:
                    st.info("Data risk/priority tidak tersedia.")

        # --- Schema + sample expander ---
        with st.expander("Spark Schema & Sample Data (maks 500 baris)"):
            if spark_res.schema_str:
                st.code(spark_res.schema_str, language="none")
            if spark_res.df_sample is not None and not spark_res.df_sample.empty:
                sdf = spark_res.df_sample.copy()
                s_members = (
                    ["Semua"] + sorted(sdf["member_name"].dropna().unique().tolist())
                    if "member_name" in sdf else ["Semua"]
                )
                s_mods = (
                    ["Semua"] + sorted(sdf["modality"].dropna().unique().tolist())
                    if "modality" in sdf else ["Semua"]
                )
                sc1, sc2 = st.columns(2)
                with sc1:
                    sm = st.selectbox("Filter Member (sample)", s_members, key="p1_sm")
                with sc2:
                    smd = st.selectbox("Filter Modality (sample)", s_mods, key="p1_smd")
                if sm != "Semua" and "member_name" in sdf:
                    sdf = sdf[sdf["member_name"] == sm]
                if smd != "Semua" and "modality" in sdf:
                    sdf = sdf[sdf["modality"] == smd]
                st.dataframe(sdf, use_container_width=True, hide_index=True)


# =============================================================================
# PAGE 2: Live Inference (9 Model AI)
# =============================================================================
elif page == "Live Inference (9 Model AI)":
    st.markdown("## Live Inference — 9 Model AI")
    st.markdown("<hr class='bda-divider' />", unsafe_allow_html=True)

    TASK_TYPES = {
        "Reza — Text (VDISC CNN+RF)": ("Reza", "Text", "Classification"),
        "Reza — Document (arXiv WidemlP)": ("Reza", "Document", "Classification"),
        "Reza — Image (WebScreenshots)": ("Reza", "Image", "Classification"),
        "Rafli — Text (BugHub)": ("Rafli", "Text", "Classification"),
        "Rafli — Document (Jira TAWOS)": ("Rafli", "Document", "Regression"),
        "Rafli — Image (UI Dark Pattern)": ("Rafli", "Image", "Classification"),
        "Fahmud — Text (Jira Severity LSTM)": ("Fahmud", "Text", "Classification"),
        "Fahmud — Document (DocMine LDA)": ("Fahmud", "Document", "Recommendation"),
        "Fahmud — Image (RICO Clustering)": ("Fahmud", "Image", "Clustering"),
    }
    BADGE_COLORS = {
        "Classification": "navy",
        "Regression": "amber",
        "Recommendation": "green",
        "Clustering": "red",
    }

    sel_model = st.selectbox("Pilih Model", list(TASK_TYPES.keys()))
    member, modality, task_type = TASK_TYPES[sel_model]
    st.markdown(
        f"Member: {badge(member, 'navy')}  Modality: {badge(modality, 'green')}  Task: {badge(task_type, BADGE_COLORS[task_type])}",
        unsafe_allow_html=True,
    )
    st.markdown("<div style='margin:12px 0'></div>", unsafe_allow_html=True)

    # ----- Model 1: VDISC -----
    if sel_model == "Reza — Text (VDISC CNN+RF)":
        st.markdown("**Input: Kode C/C++ (fungsi tunggal)**")
        preset_options = {
            "Buffer Overflow (strcpy)": (
                'void vuln(char *input) {\n'
                '    char buffer[64];\n'
                '    strcpy(buffer, input);\n'
                '    return;\n'
                '}'
            ),
            "Safe (strncpy)": (
                'void safe(char *input) {\n'
                '    char buffer[64];\n'
                '    strncpy(buffer, input, sizeof(buffer) - 1);\n'
                '    buffer[63] = 0;\n'
                '    return;\n'
                '}'
            ),
        }
        preset = st.selectbox("Preset data", ["Custom"] + list(preset_options.keys()), key="vdisc_preset")
        default_code = preset_options.get(preset, "")
        code = st.text_area("Kode C/C++", value=default_code, height=160, key="vdisc_code")
        if st.button("Prediksi", key="vdisc_predict", type="primary"):
            with st.spinner("Menjalankan inferensi..."):
                result = infer_reza_text(code)
            if "error" in result:
                st.error(result["error"])
            else:
                label_color = "red" if result["label"] == "Vulnerable" else "green"
                prob_str = f"{result['probability']:.4f}"
                st.markdown(
                    f"Verdict: {badge(result['label'], label_color)}  "
                    f"Probabilitas Vulnerable: {badge(prob_str, label_color)}",
                    unsafe_allow_html=True,
                )
                fig = go.Figure(go.Bar(
                    x=["Safe", "Vulnerable"],
                    y=[result["proba_safe"], result["proba_vulnerable"]],
                    marker_color=["#15803D", "#B91C1C"],
                ))
                fig.add_hline(y=result["threshold"], line_dash="dash", line_color="#B45309",
                              annotation_text=f"Threshold ({result['threshold']})")
                fig.update_layout(**PLOTLY_LAYOUT, title="Distribusi Probabilitas", yaxis_range=[0, 1])
                st.plotly_chart(fig, use_container_width=True)

    # ----- Model 2: arXiv -----
    elif sel_model == "Reza — Document (arXiv WidemlP)":
        st.markdown("**Input: Judul & abstrak paper**")
        preset_text = (
            "Attention Is All You Need. We propose a new simple network architecture, "
            "the Transformer, based solely on attention mechanisms, dispensing with "
            "recurrence and convolutions entirely."
        )
        preset = st.checkbox("Gunakan preset sample", key="arxiv_preset")
        text_in = st.text_area("Judul + Abstrak", value=preset_text if preset else "", height=120, key="arxiv_text")
        if st.button("Prediksi", key="arxiv_predict", type="primary"):
            with st.spinner("Menjalankan inferensi..."):
                result = infer_reza_document(text_in)
            if "error" in result:
                st.error(result["error"])
            else:
                conf_str = f"{result['confidence']:.4f}"
                st.markdown(
                    f"Kategori: {badge(result['label'], 'navy')}  Confidence: {badge(conf_str, 'green')}",
                    unsafe_allow_html=True,
                )
                labels = [x[0] for x in result["top5"]]
                probs = [x[1] for x in result["top5"]]
                fig = px.bar(x=labels, y=probs, labels={"x": "Kategori", "y": "Probabilitas"},
                             color_discrete_sequence=[PLOTLY_PALETTE[0]])
                fig.update_layout(**PLOTLY_LAYOUT, title="Top-5 Kategori")
                st.plotly_chart(fig, use_container_width=True)

    # ----- Model 3: WebScreenshots -----
    elif sel_model == "Reza — Image (WebScreenshots)":
        st.markdown("**Input: Screenshot website (.png/.jpg/.webp)**")
        uploaded = st.file_uploader("Upload gambar", type=["png", "jpg", "jpeg", "webp"], key="ws_img")
        if uploaded and st.button("Prediksi", key="ws_predict", type="primary"):
            with st.spinner("Menjalankan inferensi..."):
                result = infer_reza_image(uploaded.read())
            if "error" in result:
                st.error(result["error"])
            else:
                conf_str = f"{result['confidence']:.4f}"
                st.markdown(
                    f"Domain: {badge(result['label'], 'navy')}  Confidence: {badge(conf_str, 'green')}",
                    unsafe_allow_html=True,
                )
                labels = list(result["proba"].keys())
                probs = list(result["proba"].values())
                fig = px.bar(x=labels, y=probs, labels={"x": "Domain", "y": "Probabilitas"},
                             color_discrete_sequence=PLOTLY_PALETTE)
                fig.update_layout(**PLOTLY_LAYOUT, title="Distribusi Kelas")
                st.plotly_chart(fig, use_container_width=True)

    # ----- Model 4: BugHub -----
    elif sel_model == "Rafli — Text (BugHub)":
        st.markdown("**Input: Laporan bug/issue**")
        preset_bug = "NullPointerException when clicking submit button on login form with empty password field"
        preset = st.checkbox("Gunakan preset sample", key="bug_preset")
        text_in = st.text_area("Bug Report", value=preset_bug if preset else "", height=120, key="bug_text")
        if st.button("Prediksi", key="bug_predict", type="primary"):
            with st.spinner("Menjalankan inferensi..."):
                result = infer_rafli_text(text_in)
            if "error" in result:
                st.error(result["error"])
            else:
                conf_str = f"{result['confidence']:.4f}"
                st.markdown(
                    f"Kategori: {badge(result['label'], 'navy')}  Confidence: {badge(conf_str, 'green')}",
                    unsafe_allow_html=True,
                )
                labels = list(result["proba"].keys())
                probs = list(result["proba"].values())
                fig = px.bar(x=labels, y=probs, labels={"x": "Kategori", "y": "Probabilitas"},
                             color_discrete_sequence=PLOTLY_PALETTE)
                fig.update_layout(**PLOTLY_LAYOUT, title="Distribusi Probabilitas Kategori")
                st.plotly_chart(fig, use_container_width=True)

    # ----- Model 5: TAWOS -----
    elif sel_model == "Rafli — Document (Jira TAWOS)":
        st.markdown("**Input: Judul & deskripsi tiket Jira**")
        preset_title = "Login button not responding after password reset"
        preset_desc = (
            "After completing password reset flow, the login button on main screen becomes "
            "unresponsive. Only a full app restart resolves it. Reproducible on Android 12."
        )
        preset = st.checkbox("Gunakan preset sample", key="tawos_preset")
        title_in = st.text_input("Judul Tiket", value=preset_title if preset else "", key="tawos_title")
        desc_in = st.text_area("Deskripsi", value=preset_desc if preset else "", height=100, key="tawos_desc")
        if st.button("Prediksi", key="tawos_predict", type="primary"):
            with st.spinner("Menjalankan inferensi..."):
                result = infer_rafli_document(title_in, desc_in)
            if "error" in result:
                st.error(result["error"])
            else:
                days = result["days"]
                sla = result["sla_class"]
                sla_color = "green" if days <= 3 else ("amber" if days <= 7 else "red")
                days_str = f"{days} hari"
                st.markdown(
                    f"Estimasi Resolusi: {badge(days_str, sla_color)}  SLA Kelas: {badge(sla, sla_color)}",
                    unsafe_allow_html=True,
                )
                st.metric("Hari Estimasi", f"{days:.2f}")

    # ----- Model 6: Dark Pattern -----
    elif sel_model == "Rafli — Image (UI Dark Pattern)":
        st.markdown("**Input: Fitur UI (CSV atau form interaktif)**")
        input_mode = st.radio("Mode Input", ["Form Interaktif", "Upload CSV"], key="dp_mode")
        meta = get_rafli_image_meta() if Path("models/Rafli/rafli_image_dpdgpt_gbdt_model.joblib").exists() else {}
        feature_cols = meta.get("feature_columns", [])
        medians = meta.get("feature_medians", {})

        if input_mode == "Upload CSV":
            csv_file = st.file_uploader("Upload CSV (1+ baris fitur)", type=["csv"], key="dp_csv")
            if csv_file and st.button("Prediksi", key="dp_csv_predict", type="primary"):
                df_csv = pd.read_csv(csv_file)
                for idx, row in df_csv.iterrows():
                    if feature_cols:
                        x = np.array([row.get(c, medians.get(c, 0)) for c in feature_cols], dtype=np.float32)
                    else:
                        x = row.values.astype(np.float32)
                    with st.spinner(f"Baris {idx+1}..."):
                        result = infer_rafli_image(x)
                    if "error" in result:
                        st.error(result["error"])
                    else:
                        conf_str = f"{result['confidence']:.4f}"
                        row_label = f"Baris {idx+1}"
                        st.markdown(
                            f"{row_label}: {badge(result['label'], 'navy')}  {badge(conf_str, 'green')}",
                            unsafe_allow_html=True,
                        )
        else:  # Form
            if feature_cols:
                display_cols = feature_cols[:8]
                vals = {}
                for fc in display_cols:
                    vals[fc] = st.number_input(fc, value=float(medians.get(fc, 0.0)), key=f"dp_{fc}")
                if st.button("Prediksi", key="dp_form_predict", type="primary"):
                    full_x = np.array(
                        [vals.get(c, float(medians.get(c, 0.0))) for c in feature_cols],
                        dtype=np.float32
                    )
                    with st.spinner("Menjalankan inferensi..."):
                        result = infer_rafli_image(full_x)
                    if "error" in result:
                        st.error(result["error"])
                    else:
                        conf_str = f"{result['confidence']:.4f}"
                        st.markdown(
                            f"Pola Gelap: {badge(result['label'], 'red')}  Confidence: {badge(conf_str, 'green')}",
                            unsafe_allow_html=True,
                        )
                        labels = list(result["proba"].keys())
                        probs = list(result["proba"].values())
                        fig = px.bar(x=labels, y=probs, labels={"x": "Pola", "y": "Probabilitas"},
                                     color_discrete_sequence=PLOTLY_PALETTE)
                        fig.update_layout(**PLOTLY_LAYOUT, title="Distribusi Probabilitas Dark Pattern")
                        st.plotly_chart(fig, use_container_width=True)
            else:
                n_feat = st.number_input("Jumlah Fitur", min_value=1, max_value=200, value=10, key="dp_n")
                vals_raw = []
                for i in range(int(n_feat)):
                    vals_raw.append(st.number_input(f"Fitur {i+1}", value=0.0, key=f"dp_raw_{i}"))
                if st.button("Prediksi", key="dp_raw_predict", type="primary"):
                    x = np.array(vals_raw, dtype=np.float32)
                    with st.spinner("Menjalankan inferensi..."):
                        result = infer_rafli_image(x)
                    if "error" in result:
                        st.error(result["error"])
                    else:
                        conf_str = f"{result['confidence']:.4f}"
                        st.markdown(
                            f"Pola Gelap: {badge(result['label'], 'red')}  Confidence: {badge(conf_str, 'green')}",
                            unsafe_allow_html=True,
                        )

    # ----- Model 7: Jira LSTM -----
    elif sel_model == "Fahmud — Text (Jira Severity LSTM)":
        st.markdown("**Input: Deskripsi bug Jira**")
        preset_jira = (
            "Application crashes immediately when user opens notification panel on devices "
            "running Android 9 or below. Stack trace shows OutOfMemoryError in NotificationAdapter."
        )
        preset = st.checkbox("Gunakan preset sample", key="lstm_preset")
        text_in = st.text_area("Deskripsi Bug", value=preset_jira if preset else "", height=120, key="lstm_text")
        if st.button("Prediksi", key="lstm_predict", type="primary"):
            with st.spinner("Menjalankan inferensi..."):
                result = infer_fahmud_text(text_in)
            if "error" in result:
                st.error(result["error"])
            else:
                severity_colors = {"Critical": "red", "Major": "amber", "Minor": "green"}
                sc = severity_colors.get(result["label"], "navy")
                conf_str = f"{result['confidence']:.4f}"
                st.markdown(
                    f"Severity: {badge(result['label'], sc)}  Confidence: {badge(conf_str, sc)}",
                    unsafe_allow_html=True,
                )
                labels = list(result["proba"].keys())
                probs = list(result["proba"].values())
                fig = px.bar(x=labels, y=probs, labels={"x": "Severity", "y": "Probabilitas"},
                             color_discrete_sequence=["#B91C1C", "#B45309", "#15803D"])
                fig.update_layout(**PLOTLY_LAYOUT, title="Distribusi Probabilitas Severity")
                st.plotly_chart(fig, use_container_width=True)

    # ----- Model 8: DocMine LDA -----
    elif sel_model == "Fahmud — Document (DocMine LDA)":
        st.markdown("**Input: Teks README / dokumentasi / changelog**")
        preset_doc = (
            "This library provides fast in-memory caching with LRU eviction policy. "
            "Supports TTL-based expiry and concurrent access patterns. Benchmarks show "
            "3x improvement over Redis for single-node deployments."
        )
        preset = st.checkbox("Gunakan preset sample", key="lda_preset")
        text_in = st.text_area("Dokumentasi", value=preset_doc if preset else "", height=140, key="lda_text")
        if st.button("Analisis Topik", key="lda_predict", type="primary"):
            with st.spinner("Menjalankan inferensi..."):
                result = infer_fahmud_document(text_in)
            if "error" in result:
                st.error(result["error"])
            else:
                dominant = result["dominant_topic"]
                st.markdown(
                    f"Topik Dominan: {badge('Topik ' + str(dominant), 'navy')}",
                    unsafe_allow_html=True,
                )
                # Topic distribution chart
                topic_labels = [f"Topik {i}" for i in range(result["n_topics"])]
                fig = px.bar(
                    x=topic_labels,
                    y=result["topic_distribution"],
                    labels={"x": "Topik", "y": "Probabilitas"},
                    color_discrete_sequence=[PLOTLY_PALETTE[0]],
                )
                fig.update_layout(**PLOTLY_LAYOUT, title="Distribusi Topik")
                st.plotly_chart(fig, use_container_width=True)

                # Keywords
                with st.expander(f"Keywords Topik Dominan (Topik {dominant})"):
                    for t in result["top_keywords"]:
                        if t["topic"] == dominant:
                            st.write(", ".join(t["keywords"]))

                # Recommendations
                if result["recommendations"]:
                    st.markdown("#### Rekomendasi Repository GitHub Serupa")
                    for repo in result["recommendations"]:
                        if isinstance(repo, dict):
                            st.markdown(
                                f"- **{repo.get('name', repo.get('repo', repo))}** — {repo.get('description', '')}"
                            )
                        else:
                            st.markdown(f"- {repo}")

    # ----- Model 9: RICO K-Means -----
    elif sel_model == "Fahmud — Image (RICO Clustering)":
        st.markdown("**Input: Screenshot mobile UI atau vektor fitur CSV**")
        meta = get_fahmud_image_meta() if Path("models/Fahmud/standard_scaler.pkl").exists() else {}
        n_features = meta.get("n_features_in", None)
        input_mode = st.radio("Mode Input", ["Vektor Fitur (Manual)", "Upload CSV"], key="rico_mode")

        if input_mode == "Upload CSV":
            csv_file = st.file_uploader("Upload CSV (1 baris, tanpa header)", type=["csv"], key="rico_csv")
            if csv_file and st.button("Prediksi", key="rico_csv_predict", type="primary"):
                df_csv = pd.read_csv(csv_file, header=None)
                x = df_csv.iloc[0].values.astype(np.float32)
                with st.spinner("Menjalankan inferensi..."):
                    result = infer_fahmud_image(x)
                if "error" in result:
                    st.error(result["error"])
                else:
                    dist_str = f"{result['dist_k2']:.4f}"
                    st.markdown(
                        f"Cluster Makro (K=2): {badge(str(result['cluster_k2']), 'navy')}  "
                        f"Cluster Granular (K=28): {badge(str(result['cluster_k28']), 'green')}  "
                        f"Jarak Centroid K=2: {badge(dist_str, 'amber')}",
                        unsafe_allow_html=True,
                    )
        else:
            hint = f" ({n_features} fitur diperlukan)" if n_features else ""
            n_feat = st.number_input(f"Jumlah Fitur{hint}", min_value=1, max_value=5000,
                                     value=int(n_features) if n_features else 100, key="rico_n")
            st.caption("Masukkan nilai numerik untuk setiap fitur visual UI.")
            vals_raw = []
            for i in range(min(int(n_feat), 20)):
                vals_raw.append(st.number_input(f"Fitur {i+1}", value=0.0, key=f"rico_f_{i}"))
            if int(n_feat) > 20:
                st.info(f"Menampilkan 20 dari {n_feat} fitur. Upload CSV untuk input lengkap.")
                vals_raw += [0.0] * (int(n_feat) - 20)
            if st.button("Prediksi", key="rico_form_predict", type="primary"):
                x = np.array(vals_raw, dtype=np.float32)
                with st.spinner("Menjalankan inferensi..."):
                    result = infer_fahmud_image(x)
                if "error" in result:
                    st.error(result["error"])
                else:
                    dist_str = f"{result['dist_k2']:.4f}"
                    st.markdown(
                        f"Cluster Makro (K=2): {badge(str(result['cluster_k2']), 'navy')}  "
                        f"Cluster Granular (K=28): {badge(str(result['cluster_k28']), 'green')}  "
                        f"Jarak Centroid K=2: {badge(dist_str, 'amber')}",
                        unsafe_allow_html=True,
                    )


# =============================================================================
# PAGE 3: Unified RAG Assistant
# =============================================================================
elif page == "Unified RAG Assistant":
    st.markdown("## Unified RAG Assistant")
    st.markdown("<hr class='bda-divider' />", unsafe_allow_html=True)

    # Sidebar filters
    with st.sidebar:
        st.markdown("<div class='sidebar-header'>Filter RAG</div>", unsafe_allow_html=True)
        rag_member = st.selectbox("Member", ["Semua", "Reza", "Rafli", "Fahmud"], key="rag_member")
        rag_modality = st.selectbox("Modality", ["Semua", "Text", "Document", "Image"], key="rag_modality")
        rag_source = st.selectbox(
            "Source Type",
            ["Semua", "bda_report", "metrics_table", "model_config", "member_kb", "external_reading"],
            key="rag_source",
        )
        rag_topk = st.slider("Top-K", min_value=3, max_value=10, value=5, key="rag_topk")

    with st.spinner("Memuat RAG assets..."):
        rag = load_rag_assets()

    if not rag.ready:
        st.warning(f"RAG assets belum dimuat: {rag.error}")
        st.info("Download file RAG dari Google Drive ke folder rag_store/ terlebih dahulu.")
    else:
        # Preset questions
        PRESET_QS = [
            "Apa saja CWE yang ditemukan pada analisis VDISC dan berapa confidence-nya?",
            "Bagaimana evaluasi model DPDGPT-GBDT dan TAWOS Ridge pada data Rafli?",
            "Apa hasil clustering RICO K-Means K=2 dan K=28, dan topik apa yang dominan di DocMine LDA?",
            "Bandingkan performa 9 model AI: accuracy, F1-score, dan metrik evaluasi utama masing-masing.",
        ]
        st.markdown("**Pertanyaan Cepat:**")
        preset_cols = st.columns(2)
        for i, q in enumerate(PRESET_QS):
            with preset_cols[i % 2]:
                if st.button(q[:60] + "...", key=f"rag_preset_{i}"):
                    st.session_state["rag_input"] = q

        # Initialize chat history
        if "rag_messages" not in st.session_state:
            st.session_state["rag_messages"] = []

        col_reset, _ = st.columns([1, 5])
        with col_reset:
            if st.button("Reset Percakapan", key="rag_reset"):
                st.session_state["rag_messages"] = []
                st.rerun()

        # Display history
        for msg in st.session_state["rag_messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("citations"):
                    with st.expander(f"Sumber FAISS ({len(msg['citations'])} chunk)"):
                        for cit in msg["citations"]:
                            st.markdown(
                                citation_card(
                                    cit["rank"], cit["text"][:400],
                                    cit["source_type"], cit["score"],
                                    cit["member"], cit["modality"],
                                ),
                                unsafe_allow_html=True,
                            )

        # Chat input
        user_query = st.chat_input(
            "Tanya tentang hasil BDA Kelompok 1...",
            key="rag_chat_input",
        )
        # Also handle preset button
        if not user_query and st.session_state.get("rag_input"):
            user_query = st.session_state.pop("rag_input")

        if user_query:
            st.session_state["rag_messages"].append({"role": "user", "content": user_query})
            with st.chat_message("user"):
                st.markdown(user_query)

            with st.spinner("Mencari konteks relevan..."):
                retrieved = retrieve(
                    rag, user_query,
                    top_k=rag_topk,
                    filter_member=rag_member,
                    filter_modality=rag_modality,
                    filter_source_type=rag_source,
                )

            with st.spinner("Menghasilkan jawaban..."):
                answer, used_llm = generate_answer(user_query, retrieved)

            with st.chat_message("assistant"):
                st.markdown(answer)
                if retrieved:
                    with st.expander(f"Sumber FAISS ({len(retrieved)} chunk)"):
                        for cit in retrieved:
                            st.markdown(
                                citation_card(
                                    cit["rank"], cit["text"][:400],
                                    cit["source_type"], cit["score"],
                                    cit["member"], cit["modality"],
                                ),
                                unsafe_allow_html=True,
                            )

            st.session_state["rag_messages"].append({
                "role": "assistant",
                "content": answer,
                "citations": retrieved,
            })


# =============================================================================
# PAGE 4: Status Sistem & Katalog Model
# =============================================================================
elif page == "Status Sistem & Katalog Model":
    st.markdown("## Status Sistem & Katalog Model")
    st.markdown("<hr class='bda-divider' />", unsafe_allow_html=True)

    # Check GEMINI_API_KEY
    try:
        gemini_key = st.secrets.get("GEMINI_API_KEY", "")
        gemini_ok = bool(gemini_key) and gemini_key != "GANTI_DENGAN_GEMINI_API_KEY"
    except Exception:
        gemini_key = ""
        gemini_ok = False

    # RAG assets — load ringan tanpa SentenceTransformer untuk status audit
    with st.spinner("Mengaudit sistem..."):
        from pathlib import Path as _P2
        import json as _json2
        _faiss_ok = _P2("rag_store/group_rag_faiss.index").exists()
        _chunks_ok = _P2("rag_store/group_rag_chunks.parquet").exists()
        _manifest_ok = _P2("rag_store/group_rag_manifest.json").exists()
        _chunks_count = 0
        _manifest_data = {}
        if _chunks_ok:
            try:
                _chunks_count = len(pd.read_parquet("rag_store/group_rag_chunks.parquet"))
            except Exception:
                pass
        if _manifest_ok:
            try:
                with open("rag_store/group_rag_manifest.json", encoding="utf-8") as _f:
                    _manifest_data = _json2.load(_f)
            except Exception:
                pass
        _rag_ready = _faiss_ok and _chunks_ok

    st.markdown("### Status API & RAG")
    api_rows = [
        {"Komponen": "GEMINI_API_KEY", "Status": badge("Dikonfigurasi", "green") if gemini_ok else badge("Belum dikonfigurasi", "red"), "Info": "Lihat secrets.toml"},
        {"Komponen": "FAISS Index", "Status": badge("Siap", "green") if _faiss_ok else badge("Tidak tersedia", "red"), "Info": "rag_store/group_rag_faiss.index"},
        {"Komponen": "Chunks Parquet", "Status": badge("Siap", "green") if _chunks_ok else badge("Tidak tersedia", "red"), "Info": f"{_chunks_count:,} chunks" if _chunks_ok else "File tidak ditemukan"},
        {"Komponen": "RAG Manifest", "Status": badge("Ada", "green") if _manifest_data else badge("Tidak ada", "amber"), "Info": str(list(_manifest_data.keys()))[:80] if _manifest_data else ""},
    ]
    for row in api_rows:
        c1, c2, c3 = st.columns([3, 2, 5])
        with c1:
            st.markdown(f"**{row['Komponen']}**")
        with c2:
            st.markdown(row["Status"], unsafe_allow_html=True)
        with c3:
            st.caption(row["Info"])
    st.markdown("<hr class='bda-divider' />", unsafe_allow_html=True)

    st.markdown("### Katalog File Model")
    MODEL_FILES = [
        ("Reza", "Text", "models/Reza/vdisc_cnn_rf_artifact.joblib"),
        ("Reza", "Text", "models/Reza/vdisc_cnn_extractor.pt"),
        ("Reza", "Document", "models/Reza/arxiv_galke2022_artifact.joblib"),
        ("Reza", "Document", "models/Reza/arxiv_galke2022_widemlp.pt (via gdown)"),
        ("Reza", "Image", "models/Reza/webscreenshots_convnext_tiny_artifact.joblib"),
        ("Reza", "Image", "models/Reza/webscreenshots_convnext_tiny.pt (via gdown)"),
        ("Rafli", "Text", "models/Rafli/rafli_teks_bughub_model.joblib"),
        ("Rafli", "Document", "models/Rafli/rafli_document_tawos_ridge_model.joblib"),
        ("Rafli", "Image", "models/Rafli/rafli_image_dpdgpt_gbdt_model.joblib"),
        ("Fahmud", "Text", "models/Fahmud/Jira_LSTM_Model.pt"),
        ("Fahmud", "Text", "models/Fahmud/Jira_LSTM_Config.json"),
        ("Fahmud", "Text", "models/Fahmud/Modeling_06_1_Vocabulary.json"),
        ("Fahmud", "Document", "models/Fahmud/fahmud_doc_lda_modifikasi.joblib"),
        ("Fahmud", "Image", "models/Fahmud/standard_scaler.pkl"),
        ("Fahmud", "Image", "models/Fahmud/pca_95.pkl"),
        ("Fahmud", "Image", "models/Fahmud/kmeans_k2.pkl"),
        ("Fahmud", "Image", "models/Fahmud/kmeans_k28.pkl"),
    ]
    RAG_FILES = [
        "rag_store/group_rag_faiss.index",
        "rag_store/group_rag_chunks.parquet",
        "rag_store/group_rag_manifest.json",
        "rag_store/pyspark_unified/",
    ]

    table_rows = []
    for member, modality, path in MODEL_FILES:
        clean_path = path.replace(" (via gdown)", "")
        p = Path(clean_path)
        exists = p.exists()
        size_str = ""
        if exists:
            try:
                size_str = f"{p.stat().st_size / 1024:.1f} KB"
            except Exception:
                size_str = "?"
        via_gdown = "(via gdown)" in path
        status_html = badge("Ada", "green") if exists else (badge("gdown", "amber") if via_gdown else badge("Perlu download", "red"))
        table_rows.append({
            "Member": member,
            "Modality": modality,
            "File": clean_path,
            "Ukuran": size_str,
            "Status": status_html,
        })

    st.markdown("#### Model Files")
    for row in table_rows:
        c1, c2, c3, c4, c5 = st.columns([1.5, 1, 4, 1.5, 2])
        with c1: st.caption(row["Member"])
        with c2: st.caption(row["Modality"])
        with c3: st.caption(row["File"])
        with c4: st.caption(row["Ukuran"])
        with c5: st.markdown(row["Status"], unsafe_allow_html=True)

    st.markdown("#### RAG Store Files")
    for path in RAG_FILES:
        p = Path(path.rstrip("/"))
        exists = p.exists()
        size_str = ""
        if exists and p.is_file():
            try:
                size_str = f"{p.stat().st_size / 1024:.1f} KB"
            except Exception:
                size_str = "?"
        elif exists and p.is_dir():
            try:
                n = len(list(p.glob("*.parquet")))
                size_str = f"{n} parquet files"
            except Exception:
                size_str = "dir"
        status_html = badge("Ada", "green") if exists else badge("Perlu download", "red")
        c1, c2, c3 = st.columns([5, 2, 2])
        with c1: st.caption(path)
        with c2: st.caption(size_str)
        with c3: st.markdown(status_html, unsafe_allow_html=True)

    # PySpark status
    st.markdown("<hr class='bda-divider' />", unsafe_allow_html=True)
    st.markdown("### Status PySpark Engine")
    with st.spinner("Memeriksa PySpark..."):
        spark_res = load_spark_data()
    engine_color = "green" if spark_res.engine == "pyspark" else ("amber" if spark_res.engine == "pandas" else "red")
    st.markdown(
        f"Engine aktif: {badge(spark_res.engine.upper(), engine_color)}  "
        f"Total Records: {badge(str(spark_res.total_records), 'navy')}",
        unsafe_allow_html=True,
    )
    if spark_res.error:
        st.caption(f"Pesan: {spark_res.error}")
