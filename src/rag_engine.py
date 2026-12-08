# src/rag_engine.py
"""FAISS RAG engine + Gemini generation with graceful fallback."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st

FAISS_INDEX_PATH = "rag_store/group_rag_faiss.index"
CHUNKS_PATH = "rag_store/group_rag_chunks.parquet"
MANIFEST_PATH = "rag_store/group_rag_manifest.json"
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
GEMINI_MODEL = "gemini-2.5-flash"


class RAGAssets:
    """Container for loaded RAG assets."""

    def __init__(self):
        self.index = None
        self.chunks_df: Optional[pd.DataFrame] = None
        self.manifest: Dict[str, Any] = {}
        self.embedder = None
        self.ready: bool = False
        self.error: str = ""
        self.total_chunks: int = 0


@st.cache_resource(show_spinner=False)
def load_rag_assets() -> RAGAssets:
    """Load FAISS index, chunks parquet, manifest, and sentence-transformer."""
    assets = RAGAssets()

    missing = [p for p in [FAISS_INDEX_PATH, CHUNKS_PATH, MANIFEST_PATH] if not Path(p).exists()]
    if missing:
        assets.error = f"File RAG tidak ditemukan: {', '.join(missing)}"
        return assets

    try:
        import faiss
        assets.index = faiss.read_index(FAISS_INDEX_PATH)
    except Exception as e:
        assets.error = f"Gagal memuat FAISS index: {e}"
        return assets

    try:
        assets.chunks_df = pd.read_parquet(CHUNKS_PATH)
        assets.total_chunks = len(assets.chunks_df)
    except Exception as e:
        assets.error = f"Gagal memuat chunks parquet: {e}"
        return assets

    try:
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            assets.manifest = json.load(f)
    except Exception as e:
        assets.error = f"Gagal memuat manifest: {e}"
        return assets

    try:
        import torch
        torch.set_num_threads(2)
        from sentence_transformers import SentenceTransformer

        model_name = assets.manifest.get("embedding_model", EMBED_MODEL)
        assets.embedder = SentenceTransformer(model_name, device="cpu")
    except Exception as e:
        assets.error = f"Gagal memuat SentenceTransformer: {e}"
        return assets

    assets.ready = True
    return assets


def _norm_token(val: str) -> str:
    return str(val).strip().lower().replace("_", " ").replace("-", " ")


def _match_member(row_val: str, filter_val: str) -> bool:
    """Cocokkan 'Reza' dengan 'Reza (09020624041)' maupun sebaliknya."""
    rv = str(row_val).strip().lower()
    fv = str(filter_val).strip().lower()
    return (fv in rv) or (rv in fv)


def _match_source_type(row_val: str, filter_val: str) -> bool:
    """Cocokkan 'member_kb' / 'Member KB' / 'external_reading' secara fleksibel."""
    rv = _norm_token(row_val)
    fv = _norm_token(filter_val)
    return (fv == rv) or (fv in rv) or (rv in fv)


def retrieve(
    assets: RAGAssets,
    query: str,
    top_k: int = 5,
    filter_member: str = "Semua",
    filter_modality: str = "Semua",
    filter_source_type: str = "Semua",
) -> List[Dict[str, Any]]:
    """Encode query, search FAISS, apply metadata filters, return top results."""
    if not assets.ready or not query.strip():
        return []

    q_vec = assets.embedder.encode(
        [query], normalize_embeddings=True, show_progress_bar=False
    ).astype(np.float32)

    has_filter = any(
        f != "Semua" for f in (filter_member, filter_modality, filter_source_type)
    )
    # Perluas kandidat saat filter aktif agar hasil tetap penuh walau kategori jarang
    search_k = (
        min(max(top_k * 40, 400), assets.total_chunks)
        if has_filter
        else min(max(top_k * 5, 25), assets.total_chunks)
    )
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

        if filter_member != "Semua" and not _match_member(mem, filter_member):
            continue
        if filter_modality != "Semua" and mod.strip().lower() != filter_modality.strip().lower():
            continue
        if filter_source_type != "Semua" and not _match_source_type(src_type, filter_source_type):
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


def generate_answer(
    query: str,
    retrieved: List[Dict[str, Any]],
) -> tuple[str, bool]:
    """Generate answer with Gemini. Returns (answer_text, used_llm: bool)."""
    if not retrieved:
        return (
            "Tidak ditemukan potongan referensi yang cocok dengan filter dan pertanyaan tersebut. "
            "Coba ubah filter ke **Semua** atau gunakan kata kunci yang lebih umum.",
            False,
        )

    context_parts = [
        f"[Sumber {item['rank']}] (member={item['member']}, modality={item['modality']}, "
        f"chunk_type={item['source_type']}, source={item['source']}, sim={item['score']:.4f})\n{item['text']}"
        for item in retrieved
    ]
    context_str = "\n\n".join(context_parts)

    system_prompt = (
        "Kamu adalah asisten analitik Kelompok 1 BDA (Reza, Rafli, Fahmud). "
        "Jawab HANYA berdasarkan konteks FAISS Kelompok 1 yang diberikan. "
        "Sertakan angka metrik yang tepat jika tersedia. "
        "Kutip sumber dengan format [Sumber N] sesuai nomor yang diberikan. "
        "Jika konteks tidak cukup untuk menjawab, katakan dengan jelas bahwa informasi tidak tersedia dalam basis pengetahuan ini. "
        "Jawab dalam Bahasa Indonesia yang ringkas dan terstruktur."
    )

    try:
        api_key = _get_gemini_api_key()
        if not api_key or "GANTI_DENGAN" in api_key:
            raise ValueError("GEMINI_API_KEY belum dikonfigurasi")

        from google import genai
        client = genai.Client(api_key=api_key)

        full_prompt = (
            f"{system_prompt}\n\n"
            f"Konteks:\n{context_str}\n\n"
            f"Pertanyaan: {query}\n\n"
            "Jawaban:"
        )

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=full_prompt,
        )
        ans = (getattr(response, "text", None) or "").strip()
        if not ans:
            raise ValueError("Respon Gemini kosong")
        return ans, True

    except Exception as exc:
        reason = type(exc).__name__ if "GANTI_DENGAN" not in str(exc) else "API key belum diisi"
        fallback_lines = [
            f"**Retrieval-Only Mode** *(Gemini API tidak aktif: {reason})*\n",
            f"Pertanyaan: *{query}*\n",
            "Chunk paling relevan dari basis pengetahuan Kelompok 1:",
        ]
        for item in retrieved[:3]:
            snippet = item["text"][:320].replace("\n", " ")
            fallback_lines.append(
                f"- **[Sumber {item['rank']}]** (`sim={item['score']:.4f}`, "
                f"{item['member']} · {item['modality']} · {item['source_type']}): {snippet}..."
            )
        return "\n".join(fallback_lines), False