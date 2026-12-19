# src/rag_engine.py
"""Unified RAG Engine (FAISS IndexFlatIP + MiniLM-L12-v2 + Gemini 3.5 Flash-Lite)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

FAISS_INDEX_PATH = "rag_store/group_rag_faiss.index"
CHUNKS_PATH = "rag_store/group_rag_chunks.parquet"
MANIFEST_PATH = "rag_store/group_rag_manifest.json"
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Model utama: Gemini 3.5 Flash-Lite (sesuai spesifikasi API terbaru, tanpa parameter deprecated)
DEFAULT_GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.1-flash-lite",
]


class RAGAssets:
    def __init__(self) -> None:
        self.index = None
        self.chunks_df: Optional[pd.DataFrame] = None
        self.manifest: Dict[str, Any] = {}
        self.embedder = None
        self.ready: bool = False
        self.error: str = ""
        self.total_chunks: int = 0


@st.cache_resource(show_spinner=False)
def load_rag_assets() -> RAGAssets:
    assets = RAGAssets()
    missing = [p for p in [FAISS_INDEX_PATH, CHUNKS_PATH, MANIFEST_PATH] if not Path(p).exists()]
    if missing:
        assets.error = f"File RAG tidak ditemukan: {', '.join(missing)}"
        return assets

    try:
        import faiss
        assets.index = faiss.read_index(FAISS_INDEX_PATH)
        assets.chunks_df = pd.read_parquet(CHUNKS_PATH)
        assets.total_chunks = len(assets.chunks_df)
        assets.manifest = json.loads(Path(MANIFEST_PATH).read_text(encoding="utf-8"))
        import torch
        torch.set_num_threads(2)
        from sentence_transformers import SentenceTransformer
        model_name = assets.manifest.get("embedding_model", EMBED_MODEL)
        assets.embedder = SentenceTransformer(model_name, device="cpu")
        assets.ready = True
    except Exception as exc:
        assets.error = f"Gagal memuat aset RAG: {exc}"
    return assets


def _match_text(row_val: str, filter_val: str) -> bool:
    rv = str(row_val).strip().lower().replace("_", " ").replace("-", " ")
    fv = str(filter_val).strip().lower().replace("_", " ").replace("-", " ")
    return (fv in rv) or (rv in fv)


def search_faiss(
    assets: RAGAssets,
    query: str,
    top_k: int = 6,
    filter_member: str = "Semua",
    filter_modality: str = "Semua",
) -> List[Dict[str, Any]]:
    if not assets.ready or not query.strip():
        return []

    q_vec = assets.embedder.encode(
        [query], normalize_embeddings=True, show_progress_bar=False
    ).astype(np.float32)

    has_filter = (filter_member != "Semua") or (filter_modality != "Semua")
    search_k = min(max(top_k * 30, 200), assets.total_chunks) if has_filter else min(max(top_k * 4, 20), assets.total_chunks)
    scores, indices = assets.index.search(q_vec, search_k)

    df = assets.chunks_df
    results: List[Dict[str, Any]] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(df):
            continue
        row = df.iloc[int(idx)]
        mem = str(row.get("member", row.get("member_name", "")))
        mod = str(row.get("modality", ""))
        src_type = str(row.get("chunk_type", row.get("source_type", row.get("type", ""))))

        if filter_member != "Semua" and not _match_text(mem, filter_member):
            continue
        if filter_modality != "Semua" and mod.strip().lower() != filter_modality.strip().lower():
            continue

        results.append({
            "rank": len(results) + 1,
            "text": str(row.get("text", row.get("chunk_text", ""))),
            "score": float(score),
            "member": mem,
            "modality": mod,
            "source_type": src_type,
            "source": str(row.get("source", "")),
        })
        if len(results) >= top_k:
            break
    return results


def _get_gemini_api_key() -> str:
    try:
        key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
        if key:
            return key
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "").strip()


def _get_candidate_models() -> List[str]:
    models: List[str] = []
    try:
        cfg = str(st.secrets.get("GEMINI_MODEL", "")).strip()
        if cfg:
            models.append(cfg)
    except Exception:
        pass
    for m in DEFAULT_GEMINI_MODELS:
        if m not in models:
            models.append(m)
    return models


def _call_gemini(prompt: str) -> Tuple[Optional[str], str]:
    api_key = _get_gemini_api_key()
    if not api_key or "GANTI_DENGAN" in api_key:
        return None, "GEMINI_API_KEY belum dikonfigurasi"

    try:
        from google import genai
        client = genai.Client(api_key=api_key)
    except Exception as exc:
        return None, f"SDK google-genai error: {exc}"

    last_err = ""
    for model_name in _get_candidate_models():
        try:
            # Tidak menyertakan temperature/top_p/top_k karena deprecated pada Gemini 3.5+
            resp = client.models.generate_content(model=model_name, contents=prompt)
            text = (getattr(resp, "text", None) or "").strip()
            if text:
                return text, model_name
        except Exception as exc:
            last_err = f"{model_name}: {type(exc).__name__}"
    return None, last_err or "Tidak ada model Gemini yang merespons"


def generate_rag_answer(
    query: str,
    retrieved: List[Dict[str, Any]],
    session_context: str = "",
) -> Tuple[str, bool, str]:
    """Hasilkan jawaban RAG berbasis bukti FAISS + konteks sesi 4 Panel aktif."""
    context_blocks = [
        f"[Sumber {item['rank']}] ({item['member']} · {item['modality']} · {item['source_type']} · sim={item['score']:.4f})\n{item['text']}"
        for item in retrieved
    ]
    faiss_ctx = "\n\n".join(context_blocks) if context_blocks else "(Tidak ada potongan FAISS yang cocok.)"
    active_ctx = f"\n\nKonteks Sesi Analisis 4 Panel Aktif:\n{session_context}" if session_context.strip() else ""

    prompt = (
        "Kamu adalah asisten analitik Kelompok 1 BDA (Reza 09020624041, Rafli 09020624038, Fahmud 09030624071). "
        "Jawab berdasarkan bukti FAISS dan konteks sesi aktif di bawah ini. "
        "Kutip sumber dengan format [Sumber N] bila menggunakan bukti FAISS. "
        "Jawab dalam Bahasa Indonesia yang jelas, ringkas, konkret, dan terstruktur.\n\n"
        f"Bukti FAISS:\n{faiss_ctx}"
        f"{active_ctx}\n\n"
        f"Pertanyaan Pengguna: {query}\n\nJawaban:"
    )

    answer, info = _call_gemini(prompt)
    if answer:
        return answer, True, info

    lines = [
        f"**Mode Retrieval-Only** *(Gemini API tidak aktif: {info})*\n",
        f"Pertanyaan: *{query}*",
    ]
    if retrieved:
        lines.append("\nBukti terdekat dari FAISS Kelompok 1:")
        for item in retrieved[:4]:
            snippet = item["text"][:300].replace("\n", " ")
            lines.append(
                f"- **[Sumber {item['rank']}]** (`sim={item['score']:.4f}`, "
                f"{item['member']} · {item['modality']}): {snippet}..."
            )
    else:
        lines.append("\nBelum ada potongan referensi FAISS yang cocok. Coba ubah filter ke **Semua**.")
    return "\n".join(lines), False, info


def synthesize_fusion_report(
    assets: RAGAssets,
    composite: Dict[str, Any],
) -> Tuple[str, List[Dict[str, Any]], bool, str]:
    """Sintesis eksekutif otomatis untuk Penggabungan Akhir (Late Fusion 4 Pilar / 9 Model)."""
    summary_lines = [
        f"Composite Risk Index: {composite['composite_risk']:.2f}/100 | Health Score: {composite['health_score']:.2f}/100",
        f"Status Rilis: {composite['verdict']}",
        f"Panel 1 (Keamanan Kode & Biner, 35%): {composite['pillar_scores']['P1']:.2f}",
        f"Panel 2 (Struktur & Technical Debt, 30%): {composite['pillar_scores']['P2']:.2f}",
        f"Panel 3 (Triase Tiket & Riset, 20%): {composite['pillar_scores']['P3']:.2f}",
        f"Panel 4 (Visual Web & DOM, 15%): {composite['pillar_scores']['P4']:.2f}",
    ]
    for row in composite.get("models_table", []):
        summary_lines.append(
            f"- {row['No']}. {row['Model']} ({row['Anggota']}): Prediksi={row['Prediksi']}, "
            f"Confidence={row['Confidence']}, Risk={row['Risk (0-100)']}"
        )
    session_ctx = "\n".join(summary_lines)

    rag_query = (
        "rekomendasi mitigasi kerentanan kode VDISC malware MaleVis bug-prone technical debt "
        "triase tiket arXiv domain web WebSRC"
    )
    retrieved = search_faiss(assets, rag_query, top_k=6) if assets.ready else []

    prompt = (
        "Kamu adalah Lead Software Quality & Security Architect untuk Kelompok 1 BDA. "
        "Susun sintesis eksekutif singkat dalam 3 bagian bernomor: "
        "(1) Diagnosis Lintas 4 Panel, (2) Keterkaitan Temuan Reza–Rafli–Fahmud, "
        "dan (3) Tiga Prioritas Perbaikan Konkret berdasarkan hasil 9 model dan bukti FAISS berikut.\n\n"
        f"Hasil Penggabungan 4 Panel (9 Model):\n{session_ctx}\n\n"
        "Bukti Referensi FAISS:\n"
        + "\n".join(f"[Sumber {r['rank']}] ({r['member']}): {r['text'][:320]}" for r in retrieved)
    )

    answer, info = _call_gemini(prompt)
    if answer:
        return answer, retrieved, True, info

    p = composite["pillar_scores"]
    highest = max(p.items(), key=lambda kv: kv[1])
    pillar_names = {
        "P1": "Panel 1 (Keamanan Kode & Biner — Reza & Rafli)",
        "P2": "Panel 2 (Struktur Modul & Technical Debt — Rafli & Fahmud)",
        "P3": "Panel 3 (Triase Tiket, Eskalasi & Riset — Fahmud, Rafli & Reza)",
        "P4": "Panel 4 (Visual Web & Verifikasi DOM — Reza & Fahmud)",
    }
    fallback = (
        f"#### Sintesis Deterministik Terpadu *(Fallback: {info})*\n\n"
        f"**1. Ringkasan Eksekutif:** Sistem mencatat **Composite Risk Index {composite['composite_risk']:.2f}/100** "
        f"(**Health Score {composite['health_score']:.2f}/100**) dengan status **{composite['verdict']}**.\n\n"
        f"**2. Titik Risiko Tertinggi:** Kontribusi risiko terbesar berasal dari **{pillar_names[highest[0]]}** "
        f"dengan skor **{highest[1]:.2f}/100**.\n\n"
        "**3. Prioritas Mitigasi:**\n"
        "1. Audit fungsi C/C++ berisiko memori (ganti `strcpy`/`sprintf` ke varian aman) dan verifikasi pola biner MaleVis.\n"
        "2. Lakukan *refactoring* pada modul *bug-prone* dan turunkan *SQALE technical debt* sebelum rilis.\n"
        "3. Tindak lanjuti tiket prioritas mengacu pada domain riset arXiv serta verifikasi elemen DOM WebSRC."
    )
    return fallback, retrieved, False, info