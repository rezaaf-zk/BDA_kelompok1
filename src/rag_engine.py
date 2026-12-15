"""
Unified RAG Engine v2 (FAISS + Multilingual MiniLM + Gemini 2.5 Flash)
Mendukung:
1. Retrieval lintas 3 anggota:
   - Reza (09020624041): Draper VDISC (Text), arXiv 11-Class (Document), WebScreenshots (Image)
   - Rafli (09020624038): MaleVis 26-Class (Image), Unified Bug OO (Document), Issue Text Classifier (Text)
   - Fahmud (09030624071): Technical Debt v2.0.1 (Document), GitHub Ticket Tagger (Text), WebSRC Multimodal (Image)
2. Sintesis Akhir Terpadu Tahap 10 yang mengaitkan seluruh hasil Tahap 1 s.d. Tahap 9
"""
from __future__ import annotations
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import streamlit as st

RAG_STORE_DIR = Path("rag_store")
INDEX_PATH    = RAG_STORE_DIR / "group_rag_faiss.index"
CHUNKS_PATH   = RAG_STORE_DIR / "group_rag_chunks.parquet"
MANIFEST_PATH = RAG_STORE_DIR / "group_rag_manifest.json"
DEFAULT_EMBED = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def get_gemini_api_key() -> str:
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "").strip()


@st.cache_resource(max_entries=1, show_spinner=False)
def load_rag_resources():
    manifest = {}
    if MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    if not INDEX_PATH.exists() or not CHUNKS_PATH.exists():
        return None, None, None, manifest

    import faiss
    from sentence_transformers import SentenceTransformer

    embed_name = manifest.get("embedding_model", DEFAULT_EMBED)
    index = faiss.read_index(str(INDEX_PATH))
    df_chunks = pd.read_parquet(CHUNKS_PATH)
    embedder = SentenceTransformer(embed_name, device="cpu")
    return index, df_chunks, embedder, manifest


def retrieve_context(
    query: str,
    top_k: int = 6,
    member_filter: Optional[str] = None,
    modality_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    index, df_chunks, embedder, _ = load_rag_resources()
    if index is None or df_chunks is None or embedder is None:
        return []

    qv = embedder.encode([query], normalize_embeddings=True).astype("float32")
    search_k = min(len(df_chunks), max(top_k * 5, 30))
    scores, idxs = index.search(qv, search_k)

    results: List[Dict[str, Any]] = []
    for sc, ix in zip(scores[0], idxs[0]):
        if ix < 0 or ix >= len(df_chunks):
            continue
        row = df_chunks.iloc[int(ix)]
        if member_filter and member_filter != "Semua" and member_filter.lower() not in str(row["member"]).lower():
            continue
        if modality_filter and modality_filter != "Semua" and modality_filter.lower() != str(row["modality"]).lower():
            continue
        results.append({
            "score": float(sc),
            "member": str(row.get("member", "")),
            "modality": str(row.get("modality", "")),
            "source": str(row.get("source", "")),
            "chunk_type": str(row.get("chunk_type", "")),
            "text": str(row.get("text", "")),
        })
        if len(results) >= top_k:
            break
    return results


def _call_gemini(prompt: str, model_name: str = "gemini-2.5-flash") -> Optional[str]:
    api_key = get_gemini_api_key()
    if not api_key:
        return None
    try:
        from google import genai
        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(model=model_name, contents=prompt)
        return resp.text
    except Exception:
        try:
            import google.generativeai as genai_legacy
            genai_legacy.configure(api_key=api_key)
            model = genai_legacy.GenerativeModel(model_name)
            resp = model.generate_content(prompt)
            return resp.text
        except Exception:
            return None


def answer_rag_query(
    question: str,
    pipeline_results: Optional[Dict[int, Dict[str, Any]]] = None,
    top_k: int = 6,
) -> Dict[str, Any]:
    hits = retrieve_context(question, top_k=top_k)
    context_block = "\n".join(
        f"[{i+1}] ({h['member']} | {h['modality']} | {h['source']}, sim={h['score']:.3f}): {h['text']}"
        for i, h in enumerate(hits)
    )

    pipeline_block = ""
    if pipeline_results:
        lines = []
        for step_num in sorted(pipeline_results.keys()):
            r = pipeline_results[step_num]
            lines.append(
                f"- Tahap {step_num} ({r.get('stage_name')}): Prediksi={r.get('prediction')}, "
                f"Confidence={r.get('confidence', 0):.1%}, RiskScore={r.get('risk_score', 0)*100:.1f}/100 | "
                f"Detail={r.get('detail', '-')}"
            )
        pipeline_block = "\n\nHASIL AUDIT BERANTAI SESI AKTIF:\n" + "\n".join(lines)

    prompt = f"""Anda adalah Asisten AI Audit Perangkat Lunak & Web Terpadu Kelompok 1 (Reza, Rafli, Fahmud).
Jawab pertanyaan pengguna dalam bahasa Indonesia yang jernih, terstruktur, dan berbasis bukti nyata dari konteks RAG serta hasil audit berantai. Jangan mengarang angka metrik.

KONTEKS KNOWLEDGE BASE (FAISS):
{context_block if context_block else "(Indeks FAISS belum dimuat — gunakan hasil audit aktif di bawah.)"}
{pipeline_block}

PERTANYAAN PENGGUNA:
{question}
"""
    llm_answer = _call_gemini(prompt)
    if llm_answer is None:
        # Fallback deterministik jika GEMINI_API_KEY belum dipasang di secrets
        if hits:
            summary_lines = [
                "*(Mode Offline/Retrieval-Only — tambahkan `GEMINI_API_KEY` di `.streamlit/secrets.toml` untuk generasi jawaban penuh)*\n",
                "**Bukti Terdekat dari Unified RAG FAISS:**",
            ]
            for i, h in enumerate(hits[:4], 1):
                summary_lines.append(f"{i}. **{h['source']}** (`{h['member']} · {h['modality']}`, skor `{h['score']:.3f}`): {h['text'][:320]}...")
            llm_answer = "\n".join(summary_lines)
        else:
            llm_answer = "Indeks RAG belum ditemukan di `rag_store/` dan `GEMINI_API_KEY` belum dikonfigurasi."

    return {"answer": llm_answer, "sources": hits}


def synthesize_9_stage_audit(
    pipeline_results: Dict[int, Dict[str, Any]],
    pillar_scores: Dict[str, float],
    composite_risk: float,
) -> Dict[str, Any]:
    """Menghasilkan diagnosis akhir terpadu Tahap 10 yang mengaitkan seluruh 9 model + bukti FAISS."""
    ordered_summary = "\n".join(
        f"Tahap {k} [{pipeline_results[k]['stage_name']}]: "
        f"Prediksi={pipeline_results[k]['prediction']} | Conf={pipeline_results[k]['confidence']:.1%} | "
        f"Risk={pipeline_results[k]['risk_score']*100:.1f}/100 | Catatan={pipeline_results[k]['detail']}"
        for k in sorted(pipeline_results.keys())
    )
    query_for_rag = (
        f"Rekomendasi mitigasi untuk kerentanan kode VDISC {pipeline_results.get(1, {}).get('prediction', '')}, "
        f"malware biner MaleVis {pipeline_results.get(2, {}).get('prediction', '')}, "
        f"modul Unified Bug {pipeline_results.get(3, {}).get('prediction', '')}, "
        f"technical debt {pipeline_results.get(4, {}).get('prediction', '')}, "
        f"tiket {pipeline_results.get(5, {}).get('prediction', '')}, "
        f"eskalasi isu {pipeline_results.get(6, {}).get('prediction', '')}, "
        f"domain riset arXiv {pipeline_results.get(7, {}).get('prediction', '')}, "
        f"domain web WebScreenshots {pipeline_results.get(8, {}).get('prediction', '')}, "
        f"verifikasi WebSRC {pipeline_results.get(9, {}).get('prediction', '')}"
    )
    hits = retrieve_context(query_for_rag, top_k=6)
    ctx_str = "\n".join(f"- [{h['source']}] {h['text'][:350]}" for h in hits)

    prompt = f"""Anda adalah Arsitek Keamanan & Kualitas Perangkat Lunak Senior untuk Sistem Audit Terpadu 9 Model Kelompok 1.
Berdasarkan hasil berantai 9 tahap di bawah ini, buatlah **Laporan Sintesis Eksekutif Terpadu** dalam bahasa Indonesia dengan format:
1. **Ringkasan Status Gabungan** (jelaskan makna Composite Risk Index {composite_risk:.1f}/100).
2. **Analisis Keterkaitan Lintas Tahap** (bagaimana hasil kode C/C++ VDISC Tahap 1 & biner MaleVis Tahap 2 berdampak ke kerawanan Unified Bug Tahap 3 & utang teknis Technical Debt v2.0.1 Tahap 4, triase tiket Ticket Tagger Tahap 5 & eskalasi isu Rafli Tahap 6, pemetaan riset arXiv Tahap 7, serta domain visual WebScreenshots Tahap 8 & verifikasi DOM WebSRC Tahap 9).
3. **Top 5 Aksi Perbaikan Prioritas** (konkret dan berurutan).

HASIL LENGKAP 9 MODEL BERANTAI:
{ordered_summary}

SKOR 4 PILAR RISIKO (0-100, semakin rendah semakin sehat):
{json.dumps(pillar_scores, indent=2)}

BUKTI BENCHMARK & KONTEKS RAG KELOMPOK 1:
{ctx_str}
"""
    llm_answer = _call_gemini(prompt)
    if llm_answer is None:
        status_txt = "KRITIS — Tunda Rilis" if composite_risk >= 65 else ("WASPADA — Perlu Perbaikan Terarah" if composite_risk >= 35 else "SEHAT — Siap Rilis")
        p1_score = float(pillar_scores.get("Keamanan Kode & Biner", 0.0))
        p2_score = float(pillar_scores.get("Kualitas Struktur & Technical Debt", 0.0))
        p3_score = float(pillar_scores.get("Triase Isu & Pemetaan Solusi", 0.0))
        p4_score = float(pillar_scores.get("Integritas Web & Antarmuka", 0.0))
        s1_pred = pipeline_results.get(1, {}).get("prediction", "-")
        s2_pred = pipeline_results.get(2, {}).get("prediction", "-")
        s3_pred = pipeline_results.get(3, {}).get("prediction", "-")
        s4_pred = pipeline_results.get(4, {}).get("prediction", "-")
        s5_pred = pipeline_results.get(5, {}).get("prediction", "-")
        s6_pred = pipeline_results.get(6, {}).get("prediction", "-")
        s7_pred = pipeline_results.get(7, {}).get("prediction", "-")
        s8_pred = pipeline_results.get(8, {}).get("prediction", "-")
        s9_pred = pipeline_results.get(9, {}).get("prediction", "-")
        llm_answer = f"""### Ringkasan Status Gabungan: **{status_txt}** (Composite Risk: `{composite_risk:.1f}/100`)

1. **Pilar Keamanan Kode & Biner (Tahap 1–2):** Analisis Draper VDISC mendeteksi status `{s1_pred}` dan detektor biner MaleVis mengklasifikasikan sampel sebagai `{s2_pred}` (Skor Risiko Pilar: `{p1_score:.1f}/100`).
2. **Pilar Kualitas Struktur & Technical Debt (Tahap 3–4):** Modul diklasifikasikan sebagai `{s3_pred}` (Unified Bug) dengan status commit `{s4_pred}` (Technical Debt v2.0.1) (Skor Risiko Pilar: `{p2_score:.1f}/100`).
3. **Pilar Triase Isu & Pemetaan Solusi (Tahap 5–7):** Tiket diklasifikasikan sebagai `{s5_pred}` (GitHub Ticket Tagger) dan `{s6_pred}` (Rafli Issue Text), dengan referensi bidang riset `{s7_pred}` dari arXiv 11 Kelas (Skor Risiko Pilar: `{p3_score:.1f}/100`).
4. **Pilar Integritas Web & Antarmuka (Tahap 8–9):** Antarmuka teridentifikasi pada domain `{s8_pred}` (WebScreenshots ConvNeXt-Tiny) dengan hasil verifikasi DOM WebSRC: `{s9_pred}` (Skor Risiko Pilar: `{p4_score:.1f}/100`).

*(Mode Offline/Retrieval-Only — pastikan `GEMINI_API_KEY` valid di `.streamlit/secrets.toml` untuk menghasilkan narasi sintesis lanjutan berbasis Gemini 2.5 Flash.)*"""

    return {"synthesis": llm_answer, "sources": hits}
