# src/rag_engine.py
"""FAISS RAG engine + Gemini generation with graceful fallback."""
from __future__ import annotations
import json
from pathlib import Path
from typing import List, Dict, Any, Optional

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
        from sentence_transformers import SentenceTransformer
        assets.embedder = SentenceTransformer(EMBED_MODEL, device="cpu")
    except Exception as e:
        assets.error = f"Gagal memuat SentenceTransformer: {e}"
        return assets

    assets.ready = True
    return assets


def retrieve(
    assets: RAGAssets,
    query: str,
    top_k: int = 5,
    filter_member: str = "Semua",
    filter_modality: str = "Semua",
    filter_source_type: str = "Semua",
) -> List[Dict[str, Any]]:
    """Encode query, search FAISS, apply metadata filters, return top results."""
    if not assets.ready:
        return []

    q_vec = assets.embedder.encode(
        [query], normalize_embeddings=True, show_progress_bar=False
    ).astype(np.float32)

    # Search more than top_k to allow post-filtering
    search_k = min(top_k * 10, assets.total_chunks)
    scores, indices = assets.index.search(q_vec, search_k)

    df = assets.chunks_df
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(df):
            continue
        row = df.iloc[idx]

        # Apply filters
        if filter_member != "Semua":
            mem = str(row.get("member_name", row.get("member", "")))
            if mem.lower() != filter_member.lower():
                continue
        if filter_modality != "Semua":
            mod = str(row.get("modality", ""))
            if mod.lower() != filter_modality.lower():
                continue
        if filter_source_type != "Semua":
            src = str(row.get("source_type", row.get("type", "")))
            if src.lower() != filter_source_type.lower():
                continue

        results.append({
            "rank": len(results) + 1,
            "text": str(row.get("text", row.get("chunk_text", ""))),
            "score": float(score),
            "member": str(row.get("member_name", row.get("member", ""))),
            "modality": str(row.get("modality", "")),
            "source_type": str(row.get("source_type", row.get("type", ""))),
            "source": str(row.get("source", "")),
        })
        if len(results) >= top_k:
            break

    return results


def generate_answer(
    query: str,
    retrieved: List[Dict[str, Any]],
) -> tuple[str, bool]:
    """Generate answer with Gemini. Returns (answer_text, used_llm: bool)."""
    # Build context
    context_parts = []
    for item in retrieved:
        context_parts.append(
            f"[Sumber {item['rank']}] (member={item['member']}, modality={item['modality']}, "
            f"source_type={item['source_type']}, sim={item['score']:.4f})\n{item['text']}"
        )
    context_str = "\n\n".join(context_parts)

    system_prompt = (
        "Kamu adalah asisten analitik Kelompok 1 BDA. "
        "Jawab HANYA berdasarkan konteks FAISS Kelompok 1 yang diberikan. "
        "Sertakan angka metrik yang tepat jika tersedia. "
        "Kutip sumber dengan format [Sumber N] sesuai nomor yang diberikan. "
        "Jika konteks tidak cukup untuk menjawab, katakan dengan jelas bahwa informasi tidak tersedia dalam basis pengetahuan ini. "
        "Jawab dalam Bahasa Indonesia."
    )

    # Try Gemini
    try:
        api_key = st.secrets.get("GEMINI_API_KEY", "")
        if not api_key or api_key == "GANTI_DENGAN_GEMINI_API_KEY":
            raise ValueError("GEMINI_API_KEY tidak dikonfigurasi")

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
        return response.text, True

    except Exception:
        # Retrieval-only fallback — no traceback shown to user
        fallback_lines = ["**Retrieval-Only Mode** (Gemini API tidak tersedia)\n"]
        fallback_lines.append(f"Pertanyaan: *{query}*\n")
        if retrieved:
            fallback_lines.append("Chunk paling relevan dari basis pengetahuan:")
            for item in retrieved[:3]:
                snippet = item["text"][:300].replace("\n", " ")
                fallback_lines.append(
                    f"- **[Sumber {item['rank']}]** (sim={item['score']:.4f}, "
                    f"{item['member']}/{item['modality']}): {snippet}..."
                )
        else:
            fallback_lines.append("Tidak ada chunk relevan ditemukan.")
        return "\n".join(fallback_lines), False
