# src/rag_engine.py
"""Unified RAG Engine (Local FAISS IndexFlatIP + paraphrase-multilingual-MiniLM-L12-v2, Retrieval-Only & Deterministic Synthesis)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

FAISS_INDEX_PATH = "rag_store/group_rag_faiss.index"
CHUNKS_PATH = "rag_store/group_rag_chunks.parquet"
MANIFEST_PATH = "rag_store/group_rag_manifest.json"
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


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


def _extract_session_highlights(session_context: str) -> List[str]:
    """Ambil baris ringkasan utama dari laporan sesi audit 4 Panel aktif."""
    if not session_context.strip():
        return []
    highlights: List[str] = []
    keywords = (
        "Composite Risk Index",
        "Health Score",
        "Status Rilis",
        "Panel 1",
        "Panel 2",
        "Panel 3",
        "Panel 4",
    )
    for raw_line in session_context.splitlines():
        line = raw_line.strip()
        if line.startswith("- ") and any(kw in line for kw in keywords):
            highlights.append(line)
        if len(highlights) >= 7:
            break
    return highlights


def generate_rag_answer(
    query: str,
    retrieved: List[Dict[str, Any]],
    session_context: str = "",
) -> str:
    """Hasilkan jawaban terstruktur berbasis Local FAISS Retrieval-Only dan konteks sesi 4 Panel."""
    lines: List[str] = [
        f"**Hasil Pencarian Bukti FAISS** untuk: *{query.strip()}*",
    ]

    if retrieved:
        lines.append(f"\nDitemukan **{len(retrieved)} potongan referensi** paling relevan:\n")
        for item in retrieved:
            snippet = item["text"][:400].replace("\n", " ").strip()
            meta = " · ".join(
                part for part in [
                    item.get("member", ""),
                    item.get("modality", ""),
                    item.get("source_type", ""),
                ] if part
            )
            lines.append(
                f"- **[Sumber {item['rank']}]** (`sim={item['score']:.4f}` · {meta}): {snippet}"
                f"{'...' if len(item['text']) > 400 else ''}"
            )
    else:
        lines.append(
            "\nBelum ada potongan referensi FAISS yang cocok dengan kata kunci dan filter saat ini. "
            "Coba ubah filter **Anggota** atau **Modalitas** ke **Semua**, atau gunakan kata kunci yang lebih umum."
        )

    highlights = _extract_session_highlights(session_context)
    if highlights:
        lines.append("\n**Ringkasan Konteks Sesi Audit 4 Panel Aktif:**")
        lines.extend(highlights)

    return "\n".join(lines)


def synthesize_fusion_report(
    assets: RAGAssets,
    composite: Dict[str, Any],
) -> Tuple[str, List[Dict[str, Any]]]:
    """Sintesis deterministik terpadu untuk Penggabungan Akhir (Late Fusion 4 Pilar / 9 Model + FAISS)."""
    p = composite["pillar_scores"]
    pillar_meta = {
        "P1": ("Panel 1 (Keamanan Kode & Biner — Reza & Rafli)", 35),
        "P2": ("Panel 2 (Struktur Modul & Technical Debt — Rafli & Fahmud)", 30),
        "P3": ("Panel 3 (Triase Tiket, Eskalasi & Riset — Fahmud, Rafli & Reza)", 20),
        "P4": ("Panel 4 (Visual Web & Verifikasi DOM — Reza & Fahmud)", 15),
    }
    ordered_pillars = sorted(p.items(), key=lambda kv: kv[1], reverse=True)
    highest_id, highest_score = ordered_pillars[0]

    rag_query = (
        "rekomendasi mitigasi kerentanan kode VDISC malware MaleVis bug-prone technical debt "
        "triase tiket arXiv domain web WebSRC"
    )
    retrieved = search_faiss(assets, rag_query, top_k=6) if assets.ready else []

    pillar_lines = [
        f"- **{pillar_meta[pid][0]}** (bobot {pillar_meta[pid][1]}%): skor risiko **{float(score):.2f}/100**"
        for pid, score in [("P1", p["P1"]), ("P2", p["P2"]), ("P3", p["P3"]), ("P4", p["P4"])]
    ]

    model_lines = []
    for row in composite.get("models_table", []):
        model_lines.append(
            f"- **Model {row['No']} · {row['Model']}** ({row['Anggota']}): "
            f"`{row['Prediksi']}` (Confidence `{row['Confidence']}`, Risk `{float(row['Risk (0-100)']):.2f}/100`)"
        )

    mitigation_map = {
        "P1": (
            f"**Keamanan Kode & Biner ({p['P1']:.2f}/100):** Audit fungsi C/C++ berisiko memori "
            "(ganti `strcpy`/`sprintf` ke varian terbatas seperti `strncpy`/`snprintf`) dan verifikasi ulang "
            "pola byte-plot biner pada klasifikasi MaleVis."
        ),
        "P2": (
            f"**Struktur Modul & Technical Debt ({p['P2']:.2f}/100):** Prioritaskan *refactoring* pada modul "
            "*bug-prone* (turunkan `WMC`/`CBO`/kompleksitas siklomatik) serta kurangi pelanggaran *critical* "
            "dan *SQALE technical debt* sebelum rilis."
        ),
        "P3": (
            f"**Triase Tiket, Eskalasi & Riset ({p['P3']:.2f}/100):** Eskalasikan tiket kategori *bug* prioritas tinggi, "
            "lengkapi rencana perbaikan mengacu pada domain riset arXiv yang dipetakan."
        ),
        "P4": (
            f"**Visual Web & Verifikasi DOM ({p['P4']:.2f}/100):** Pastikan kesesuaian tampilan antarmuka "
            "dengan domain target serta validasi elemen HTML/DOM penting melalui hasil tanya-jawab WebSRC."
        ),
    }
    priority_lines = [
        f"{idx}. {mitigation_map[pid]}"
        for idx, (pid, _) in enumerate(ordered_pillars, start=1)
    ]

    sections = [
        "#### Sintesis Rekomendasi Terpadu (FAISS + Rule-Based)",
        (
            f"**1. Ringkasan Eksekutif:** Sistem mencatat **Composite Risk Index {composite['composite_risk']:.2f}/100** "
            f"(**Health Score {composite['health_score']:.2f}/100**) dengan status **{composite['verdict']}** "
            f"dari bobot 4 pilar (**35% / 30% / 20% / 15%**). "
            f"Kontribusi risiko tertinggi berada pada **{pillar_meta[highest_id][0]}** "
            f"dengan skor **{highest_score:.2f}/100**."
        ),
        "**2. Diagnosis Lintas 4 Pilar & 9 Model:**\n"
        + "\n".join(pillar_lines)
        + ("\n\n" + "\n".join(model_lines) if model_lines else ""),
        "**3. Prioritas Aksi Mitigasi (Diurutkan dari Risiko Tertinggi):**\n" + "\n".join(priority_lines),
    ]

    if retrieved:
        ref_lines = []
        for item in retrieved[:3]:
            snippet = item["text"][:220].replace("\n", " ").strip()
            ref_lines.append(
                f"- **[Sumber {item['rank']}]** ({item['member']} · {item['modality']} · `sim={item['score']:.4f}`): "
                f"{snippet}{'...' if len(item['text']) > 220 else ''}"
            )
        sections.append("**4. Rujukan Bukti Mitigasi dari FAISS:**\n" + "\n".join(ref_lines))

    return "\n\n".join(sections), retrieved
