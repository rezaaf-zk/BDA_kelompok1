"""
Unified RAG Engine v2.1 (FAISS + Multilingual MiniLM + Gemini 2.5 Flash)
Mendukung:
1. Retrieval lintas 3 anggota (Reza, Rafli [MaleVis/UnifiedBug/Teks], Fahmud [TicketTagger/TDv2/WebSRC])
2. Sintesis Akhir Terpadu Tahap 10 yang mengaitkan seluruh hasil Tahap 1 s.d. Tahap 9
3. Deteksi otomatis API Key Google AI Studio (AIza...) & Vertex AI Express Mode (AQ....)
   serta pelaporan error asli apabila panggilan API gagal.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import streamlit as st

RAG_STORE_DIR = Path("rag_store")
INDEX_PATH    = RAG_STORE_DIR / "group_rag_faiss.index"
CHUNKS_PATH   = RAG_STORE_DIR / "group_rag_chunks.parquet"
MANIFEST_PATH = RAG_STORE_DIR / "group_rag_manifest.json"
DEFAULT_EMBED = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_MODEL = "gemini-3.5-flash-lite"


def get_gemini_api_key() -> str:
    """Ambil GEMINI_API_KEY dari st.secrets (root atau section [gemini]) maupun env var."""
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
        if "gemini" in st.secrets and "api_key" in st.secrets["gemini"]:
            return str(st.secrets["gemini"]["api_key"]).strip()
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "").strip()


def get_gemini_status() -> Dict[str, Any]:
    """Status koneksi konfigurasi API Key untuk indikator UI Tab RAG."""
    key = get_gemini_api_key()
    if not key or key.startswith("GANTI_DENGAN_"):
        return {"configured": False, "mode": "Offline", "model": DEFAULT_MODEL}
    key_type = "Vertex AI Express" if key.startswith("AQ.") else "Google AI Studio"
    return {"configured": True, "mode": key_type, "model": DEFAULT_MODEL}


@st.cache_resource(max_entries=1, show_spinner=False)
def load_rag_resources():
    manifest: Dict[str, Any] = {}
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


FALLBACK_MODELS = ("gemini-2.5-flash-lite", "gemini-2.0-flash")

def _call_gemini(
    prompt: str,
    model_name: str = DEFAULT_MODEL,
) -> Tuple[Optional[str], Optional[str]]:
    api_key = get_gemini_api_key()
    if not api_key or api_key.startswith("GANTI_DENGAN_"):
        return None, "GEMINI_API_KEY belum diatur di Streamlit Secrets atau .streamlit/secrets.toml."

    try:
        from google import genai
    except ImportError as e:
        return None, f"Package 'google-genai' belum terinstal ({e})."

    errors: List[str] = []
    candidate_models = [model_name] + [m for m in FALLBACK_MODELS if m != model_name]

    # 1. Prioritas utama: Google AI Studio (vertexai=False) untuk semua format key (AIza maupun AQ.)
    try:
        client_studio = genai.Client(vertexai=False, api_key=api_key)
        for m in candidate_models:
            try:
                resp = client_studio.models.generate_content(model=m, contents=prompt)
                text = getattr(resp, "text", None)
                if text and text.strip():
                    return text.strip(), None
                errors.append(f"AI Studio ({m}): respons kosong")
            except Exception as e:
                err_str = f"{type(e).__name__}: {e}"
                errors.append(f"AI Studio ({m}): {err_str}")
                if "API_KEY_INVALID" in err_str or "401" in err_str or "403" in err_str:
                    break
    except Exception as e:
        errors.append(f"AI Studio init: {type(e).__name__}: {e}")

    # 2. Cadangan: Vertex AI Express (vertexai=True) hanya jika AI Studio gagal
    try:
        client_vertex = genai.Client(vertexai=True, api_key=api_key)
        resp_v = client_vertex.models.generate_content(model=model_name, contents=prompt)
        text_v = getattr(resp_v, "text", None)
        if text_v and text_v.strip():
            return text_v.strip(), None
        errors.append(f"Vertex AI ({model_name}): respons kosong")
    except Exception as e:
        errors.append(f"Vertex AI ({model_name}): {type(e).__name__}: {e}")

    return None, " | ".join(errors[:2])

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
    llm_answer, llm_error = _call_gemini(prompt)
    if llm_answer is None:
        if hits:
            summary_lines = [
                f"*(Mode Retrieval-Only — panggilan Gemini gagal: `{llm_error}`)*\n",
                "**Bukti Terdekat dari Unified RAG FAISS:**",
            ]
            for i, h in enumerate(hits[:4], 1):
                summary_lines.append(
                    f"{i}. **{h['source']}** (`{h['member']} · {h['modality']}`, skor `{h['score']:.3f}`): "
                    f"{h['text'][:320]}..."
                )
            llm_answer = "\n".join(summary_lines)
        else:
            llm_answer = f"Indeks RAG belum ditemukan di `rag_store/` dan panggilan Gemini gagal (`{llm_error}`)."

    return {"answer": llm_answer, "sources": hits, "llm_error": llm_error}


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
        f"Rekomendasi mitigasi untuk kerentanan {pipeline_results.get(1, {}).get('prediction', '')}, "
        f"malware {pipeline_results.get(2, {}).get('prediction', '')}, "
        f"bug {pipeline_results.get(3, {}).get('prediction', '')}, "
        f"technical debt {pipeline_results.get(4, {}).get('prediction', '')}, "
        f"tiket {pipeline_results.get(5, {}).get('prediction', '')}, "
        f"domain riset {pipeline_results.get(7, {}).get('prediction', '')}, "
        f"web {pipeline_results.get(8, {}).get('prediction', '')}"
    )
    hits = retrieve_context(query_for_rag, top_k=6)
    ctx_str = "\n".join(f"- [{h['source']}] {h['text'][:350]}" for h in hits)

    prompt = f"""Anda adalah Arsitek Keamanan & Kualitas Perangkat Lunak Senior untuk Sistem Audit Terpadu 9 Model Kelompok 1.
Berdasarkan hasil berantai 9 tahap di bawah ini, buatlah **Laporan Sintesis Eksekutif Terpadu** dalam bahasa Indonesia dengan format:
1. **Ringkasan Status Gabungan** (jelaskan makna Composite Risk Index {composite_risk:.1f}/100).
2. **Analisis Keterkaitan Lintas Tahap** (bagaimana hasil kode C/C++ Tahap 1 & biner MaleVis Tahap 2 berdampak ke kerawanan bug Tahap 3, utang teknis Tahap 4, triase tiket Tahap 5–6, rekomendasi riset arXiv Tahap 7, dan integritas web Tahap 8–9).
3. **Top 5 Aksi Perbaikan Prioritas** (konkret dan berurutan).

HASIL LENGKAP 9 MODEL BERANTAI:
{ordered_summary}

SKOR 4 PILAR RISIKO (0-100, semakin rendah semakin sehat):
{json.dumps(pillar_scores, indent=2)}

BUKTI BENCHMARK & KONTEKS RAG KELOMPOK 1:
{ctx_str}
"""
    llm_answer, llm_error = _call_gemini(prompt)
    if llm_answer is None:
        status_txt = (
            "KRITIS — Tunda Rilis"
            if composite_risk >= 65
            else ("WASPADA — Perlu Perbaikan Terarah" if composite_risk >= 35 else "SEHAT — Siap Rilis")
        )
        llm_answer = f"""### Ringkasan Status Gabungan: **{status_txt}** (Composite Risk: `{composite_risk:.1f}/100`)

1. **Pilar Keamanan Kode & Biner (Tahap 1–2):** Analisis VDISC mendeteksi status `{pipeline_results[1]['prediction']}` dan detektor biner MaleVis mengklasifikasikan sampel sebagai `{pipeline_results[2]['prediction']}` (Skor Risiko Pilar 1: `{pillar_scores['Keamanan Kode & Biner']:.1f}/100`).
2. **Pilar Kualitas Struktur & Utang Teknis (Tahap 3–4):** Modul diklasifikasikan `{pipeline_results[3]['prediction']}` (Unified Bug) dengan status commit `{pipeline_results[4]['prediction']}` (Technical Debt v2.0.1) (Skor Risiko Pilar 2: `{pillar_scores['Kualitas Struktur & Technical Debt']:.1f}/100`).
3. **Pilar Triase Isu & Pemetaan Riset (Tahap 5–7):** Tiket diklasifikasikan sebagai `{pipeline_results[5]['prediction']}` (Ticket Tagger) dan `{pipeline_results[6]['prediction']}` (Rafli Issue Model), dengan referensi bidang ilmu utama `{pipeline_results[7]['prediction']}` dari arXiv (Skor Risiko Pilar 3: `{pillar_scores['Triase Isu & Pemetaan Solusi']:.1f}/100`).
4. **Pilar Integritas Web & DOM (Tahap 8–9):** Antarmuka teridentifikasi pada domain `{pipeline_results[8]['prediction']}` (WebScreenshots) dengan hasil verifikasi WebSRC: `{pipeline_results[9]['prediction']}` (Skor Risiko Pilar 4: `{pillar_scores['Integritas Web & Antarmuka']:.1f}/100`).

*(Mode Sintesis Deterministik — panggilan Gemini gagal: `{llm_error}`)*"""

    return {"synthesis": llm_answer, "sources": hits, "llm_error": llm_error}