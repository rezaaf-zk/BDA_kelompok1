# Kelompok 1 BDA — Analytics Portal

Streamlit web application untuk presentasi hasil Big Data Analytics kelompok 1.

## Struktur Proyek

```
app.py                        # Entry point utama
requirements.txt
packages.txt
src/
    auth.py                   # Login & session management
    ui_theme.py               # Custom CSS & komponen UI
    pyspark_engine.py         # PySpark aggregasi & eksplorasi data
    rag_engine.py             # FAISS RAG + Gemini generation
    inference_engine.py       # 9 model AI inference
rag_store/                    # Diisi dari Google Drive (FAISS index + parquet)
models/                       # Diisi dari Google Drive (bobot model)
```

## Setup

1. Clone repo
2. Install dependencies: `pip install -r requirements.txt`
3. Copy `.streamlit/secrets.toml.example` ke `.streamlit/secrets.toml` dan isi nilai yang sesuai
4. Download asset model dari Google Drive ke `models/` dan `rag_store/`
5. Jalankan: `streamlit run app.py`

## Model Assets (dari Google Drive)

Download dari: https://drive.google.com/drive/folders/1p3xQDRh251S5sAzcERZbA11uPwWpP9-C

### models/reza/
- `vdisc_cnn_rf_artifact.joblib` + `vdisc_cnn_extractor.pt`
- `arxiv_galke2022_artifact.joblib` (+ `arxiv_galke2022_widemlp.pt` via gdown)
- `webscreenshots_convnext_tiny_artifact.joblib` (+ `.pt` via gdown)

### models/rafli/
- `rafli_teks_bughub_model.joblib`
- `rafli_document_tawos_ridge_model.joblib`
- `rafli_image_dpdgpt_gbdt_model.joblib`

### models/fahmud/
- `Jira_LSTM_Model.pt`, `Jira_LSTM_Config.json`, `Modeling_06_1_Vocabulary.json`
- `fahmud_doc_lda_modifikasi.joblib`
- `standard_scaler.pkl`, `pca_95.pkl`, `kmeans_k2.pkl`, `kmeans_k28.pkl`

### rag_store/
- `group_rag_faiss.index`
- `group_rag_chunks.parquet`
- `group_rag_manifest.json`
- `pyspark_unified/` (9 parquet files)

## Autentikasi

Login menggunakan kredensial yang ada di `secrets.toml`. Lihat `secrets.toml.example` untuk formatnya.
