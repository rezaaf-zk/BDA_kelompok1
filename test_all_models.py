# test_all_models.py
"""End-to-end local test script for all 9 models, unified Parquet audit, and FAISS RAG."""
from __future__ import annotations

import io
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

# Redam warning Streamlit saat dijalankan via python CLI biasa
logging.getLogger("streamlit").setLevel(logging.ERROR)

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference_engine import (
    get_fahmud_image_meta,
    get_rafli_image_meta,
    infer_fahmud_document,
    infer_fahmud_image,
    infer_fahmud_text,
    infer_rafli_document,
    infer_rafli_image,
    infer_rafli_text,
    infer_reza_document,
    infer_reza_image,
    infer_reza_text,
)
from src.rag_engine import load_rag_assets, retrieve


def audit_parquet_files() -> None:
    print("=" * 88)
    print("BAGIAN 1: AUDIT 9 FILE PARQUET (CEK PENYEBAB ACC_PCT 0% / NULL)")
    print("=" * 88)
    pdir = ROOT / "rag_store" / "pyspark_unified"
    if not pdir.exists():
        print(f"[SKIP] Folder tidak ditemukan: {pdir}\n")
        return

    for fp in sorted(pdir.glob("*.parquet")):
        df = pd.read_parquet(fp)
        valid_cor = df["is_correct"].dropna()
        acc_str = f"{valid_cor.astype(float).mean() * 100:6.2f}%" if len(valid_cor) > 0 else "   N/A "
        pairs = list(zip(df["actual_label"].head(3).tolist(), df["predicted_label"].head(3).tolist()))
        print(f"{fp.name:<28} | rows={len(df):>5,} | acc={acc_str} | contoh (actual -> pred): {pairs}")
    print()


def make_dummy_screenshot_bytes() -> bytes:
    """Buat gambar PNG 256x256 di memori untuk menguji model Vision (Reza Image)."""
    img = Image.new("RGB", (256, 256), color=(245, 247, 250))
    # Tambah blok warna sederhana agar tidak seragam polos
    for x in range(20, 236):
        for y in range(20, 70):
            img.putpixel((x, y), (30, 58, 95))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def run_model_tests() -> None:
    print("=" * 88)
    print("BAGIAN 2: SMOKE TEST LIVE INFERENCE SEMUA 9 MODEL")
    print("=" * 88)

    def _test_rafli_image():
        meta = get_rafli_image_meta()
        cols = meta.get("feature_columns", [])
        meds = meta.get("feature_medians", {})
        if not cols:
            return {"error": "Metadata feature_columns kosong (file model tidak ditemukan)."}
        vec = np.array([float(meds.get(c, 0.0)) for c in cols], dtype=np.float64)
        return infer_rafli_image(vec)

    def _test_fahmud_image():
        meta = get_fahmud_image_meta()
        n_feat = meta.get("n_features_in")
        if not n_feat:
            return {"error": "Metadata n_features_in kosong (file .pkl Fahmud tidak ditemukan)."}
        vec = np.linspace(0.1, 0.9, int(n_feat), dtype=np.float64)
        return infer_fahmud_image(vec)

    tests = [
        (
            "1. Reza   | Text     (VDISC CNN+RF)",
            lambda: infer_reza_text(
                'void copy_buf(char *src) { char dst[32]; strcpy(dst, src); printf("%s", dst); }'
            ),
            lambda r: f"label={r['label']} | prob_vuln={r['probability']:.4f} (thr={r['threshold']})",
        ),
        (
            "2. Reza   | Document (arXiv WideMLP)",
            lambda: infer_reza_document(
                "We propose a vision transformer architecture for real-time object detection "
                "and semantic segmentation on high-resolution benchmark datasets."
            ),
            lambda r: f"label={r['label']} | conf={r['confidence']:.4f} | top3={[(k, round(v, 3)) for k, v in r['top5'][:3]]}",
        ),
        (
            "3. Reza   | Image    (WebScreenshots ConvNeXt)",
            lambda: infer_reza_image(make_dummy_screenshot_bytes()),
            lambda r: f"label={r['label']} | conf={r['confidence']:.4f}",
        ),
        (
            "4. Rafli  | Text     (BugHub LR)",
            lambda: infer_rafli_text(
                "Application crashes with NullPointerException when submitting empty login form."
            ),
            lambda r: f"label={r['label']} | conf={r['confidence']:.4f}",
        ),
        (
            "5. Rafli  | Document (Jira TAWOS Ridge Log)",
            lambda: infer_rafli_document(
                "Fix Kafka consumer memory leak",
                "Heap usage grows continuously under high throughput until OutOfMemoryError occurs.",
            ),
            lambda r: f"pred={r['days']} ({r.get('target_unit', '')}) | SLA={r['sla_class']}",
        ),
        (
            "6. Rafli  | Image    (UI Dark Pattern GBDT)",
            _test_rafli_image,
            lambda r: f"label={r['label']} | conf={r['confidence']:.4f} | n_feat={len(r.get('feature_columns', []))}",
        ),
        (
            "7. Fahmud | Text     (Jira Severity LSTM)",
            lambda: infer_fahmud_text(
                "Database corruption and complete service outage after upgrading authentication module."
            ),
            lambda r: f"label={r['label']} | conf={r['confidence']:.4f}",
        ),
        (
            "8. Fahmud | Document (DocMine SE-Tuned LDA)",
            lambda: infer_fahmud_document(
                "Install dependencies via pip, run pytest unit tests, and build Docker image. MIT License."
            ),
            lambda r: f"topic={r.get('dominant_topic_label', r['dominant_topic'])} | recs={len(r.get('recommendations', []))}",
        ),
        (
            "9. Fahmud | Image    (RICO K-Means K=2/K=28)",
            _test_fahmud_image,
            lambda r: f"K2=Cluster_{r['cluster_k2']} | K28=Cluster_{r['cluster_k28']} (in={r['n_features_expected']} -> pca={r['n_pca_components']})",
        ),
    ]

    passed = 0
    for name, fn, fmt in tests:
        t0 = time.perf_counter()
        try:
            res = fn()
            dt = time.perf_counter() - t0
            if isinstance(res, dict) and "error" in res:
                print(f"[FAIL] {name:<46} ({dt:5.2f}s) -> {res['error']}")
            else:
                passed += 1
                print(f"[PASS] {name:<46} ({dt:5.2f}s) -> {fmt(res)}")
        except Exception as exc:
            dt = time.perf_counter() - t0
            print(f"[ERR ] {name:<46} ({dt:5.2f}s) -> {type(exc).__name__}: {exc}")

    print(f"\nRingkasan Uji Model: {passed} / {len(tests)} LOLOS.\n")


def run_rag_test() -> None:
    print("=" * 88)
    print("BAGIAN 3: SMOKE TEST UNIFIED RAG + FILTER ANGGOTA")
    print("=" * 88)
    assets = load_rag_assets()
    if not assets.ready:
        print(f"[FAIL] RAG tidak siap: {assets.error}\n")
        return

    print(f"[PASS] FAISS dimuat: {assets.total_chunks:,} chunks")
    checks = [
        ("Reza", "Apa akurasi model ConvNeXt WebScreenshots dan WideMLP arXiv?"),
        ("Rafli", "Bagaimana performa BugHub dan DPDGPT-GBDT?"),
        ("Fahmud", "Apa topik utama DocMine dan cluster RICO UI?"),
    ]
    for member, q in checks:
        docs = retrieve(assets, q, top_k=2, filter_member=member)
        status = "PASS" if docs else "FAIL"
        top_info = f"top1=[{docs[0]['score']:.3f}] {docs[0]['member']} | {docs[0]['source']}" if docs else "0 hasil"
        print(f"[{status}] Filter='{member:<6}' | {top_info}")
    print()


if __name__ == "__main__":
    audit_parquet_files()
    run_model_tests()
    run_rag_test()