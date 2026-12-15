"""
Pengujian End-to-End Seluruh 9 Tahap Berantai + Sintesis Akhir Tahap 10 (Kelompok 1)
Jalankan dengan: python test_all_models.py
"""
import io
import numpy as np
from PIL import Image, ImageDraw

from src.inference_engine import (
    bytes_to_malevis_rgb,
    infer_stage1_vdisc,
    infer_stage2_malevis,
    infer_stage3_unified_bug,
    infer_stage4_technical_debt,
    infer_stage5_ticket_tagger,
    infer_stage6_rafli_text,
    infer_stage7_arxiv,
    infer_stage8_webscreenshots,
    infer_stage9_websrc,
)
from src.pyspark_engine import load_unified_analytics
import src.rag_engine as rag_engine


def make_dummy_screenshot() -> bytes:
    img = Image.new("RGB", (320, 480), (242, 246, 250))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 320, 50], fill=(15, 23, 42))
    draw.rectangle([20, 70, 300, 180], fill=(15, 118, 110))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _wrap_stage(step: int, stage_name: str, pillar: str, res: dict) -> dict:
    return {
        "step": step,
        "stage_name": stage_name,
        "pillar": pillar,
        "mode": res.get("mode", "-"),
        "prediction": str(res.get("prediction", "-")),
        "confidence": float(res.get("confidence", 0.0)),
        "risk_score": float(res.get("risk_score", 0.0)),
        "detail": str(res.get("detail", "-")),
        "raw": res,
    }


def main():
    print("=" * 78)
    print("SMOKE TEST 9 TAHAP BERANTAI + SINTESIS TAHAP 10 — BDA KELOMPOK 1")
    print("=" * 78)

    sample_code = 'void f(char *s) { char b[32]; strcpy(b, s); }'
    r1 = infer_stage1_vdisc(sample_code)
    print(f"[1/10] Reza Text (VDISC)          -> {r1['prediction']} | conf={r1['confidence']:.2%} | {r1['mode']}")

    byte_png = bytes_to_malevis_rgb(sample_code.encode("utf-8"))
    r2 = infer_stage2_malevis(byte_png, stage1_risk=r1["risk_score"])
    print(f"[2/10] Rafli Image (MaleVis)      -> {r2['prediction']} | conf={r2['confidence']:.2%} | {r2['mode']}")

    r3 = infer_stage3_unified_bug({"WMC": 26, "CBO": 14, "RFC": 48, "LLOC": 240, "McCC": 11})
    print(f"[3/10] Rafli Doc (Unified Bug)    -> {r3['prediction']} | conf={r3['confidence']:.2%} | {r3['mode']}")

    r4 = infer_stage4_technical_debt(
        {
            "CRITICAL_VIOLATIONS": 3,
            "MAJOR_VIOLATIONS": 11,
            "COGNITIVE_COMPLEXITY": 34,
            "VULNERABILITIES": 2,
            "CODE_SMELLS": 22,
            "SQALE_INDEX": 240,
        },
        stage3_risk=r3["risk_score"],
    )
    print(f"[4/10] Fahmud Doc (TD v2.0.1)     -> {r4['prediction']} | conf={r4['confidence']:.2%} | {r4['mode']}")

    issue_txt = "Critical buffer overflow vulnerability and crash in production parser module"
    r5 = infer_stage5_ticket_tagger(issue_txt)
    print(f"[5/10] Fahmud Text (TicketTagger) -> {r5['prediction']} | conf={r5['confidence']:.2%} | {r5['mode']}")

    r6 = infer_stage6_rafli_text(issue_txt, stage5_tag=r5["prediction"])
    print(f"[6/10] Rafli Text (Issue)         -> {r6['prediction']} | conf={r6['confidence']:.2%} | {r6['mode']}")

    r7 = infer_stage7_arxiv(issue_txt)
    print(f"[7/10] Reza Doc (arXiv 11-Class)  -> {r7['prediction']} | conf={r7['confidence']:.2%} | {r7['mode']}")

    ui_png = make_dummy_screenshot()
    r8 = infer_stage8_webscreenshots(ui_png)
    print(f"[8/10] Reza Image (WebScreenshots)-> {r8['prediction']} | conf={r8['confidence']:.2%} | {r8['mode']}")

    html_snip = "<table><tr><th>Status Layanan</th><td>Aktif</td></tr></table>"
    r9 = infer_stage9_websrc(ui_png, html_snip, "Apa status layanan?")
    print(f"[9/10] Fahmud MM (WebSRC)         -> {r9['prediction']} | conf={r9['confidence']:.2%} | {r9['mode']}")

    pipeline_results = {
        1: _wrap_stage(1, "Audit Kerentanan Kode", "Keamanan Kode & Biner", r1),
        2: _wrap_stage(2, "Deteksi Malware Biner", "Keamanan Kode & Biner", r2),
        3: _wrap_stage(3, "Analisis Modul Bug-Prone", "Kualitas Struktur & Technical Debt", r3),
        4: _wrap_stage(4, "Prediksi Technical Debt", "Kualitas Struktur & Technical Debt", r4),
        5: _wrap_stage(5, "Triase Tiket Isu Otomatis", "Triase Isu & Pemetaan Solusi", r5),
        6: _wrap_stage(6, "Eskalasi & Verifikasi Isu", "Triase Isu & Pemetaan Solusi", r6),
        7: _wrap_stage(7, "Pemetaan Domain Riset Solusi", "Triase Isu & Pemetaan Solusi", r7),
        8: _wrap_stage(8, "Klasifikasi Domain Visual Web", "Integritas Web & Antarmuka", r8),
        9: _wrap_stage(9, "Verifikasi QA DOM Multimodal", "Integritas Web & Antarmuka", r9),
    }

    pillar_scores = {}
    for p_name in [
        "Keamanan Kode & Biner",
        "Kualitas Struktur & Technical Debt",
        "Triase Isu & Pemetaan Solusi",
        "Integritas Web & Antarmuka",
    ]:
        vals = [r["risk_score"] * 100.0 for r in pipeline_results.values() if r["pillar"] == p_name]
        pillar_scores[p_name] = round(float(np.mean(vals)), 1)

    composite_risk = round(
        0.35 * pillar_scores["Keamanan Kode & Biner"]
        + 0.25 * pillar_scores["Kualitas Struktur & Technical Debt"]
        + 0.25 * pillar_scores["Triase Isu & Pemetaan Solusi"]
        + 0.15 * pillar_scores["Integritas Web & Antarmuka"],
        1,
    )

    orig_call = rag_engine._call_gemini
    try:
        rag_engine._call_gemini = lambda *args, **kwargs: None
        syn = rag_engine.synthesize_9_stage_audit(pipeline_results, pillar_scores, composite_risk)
    finally:
        rag_engine._call_gemini = orig_call

    assert isinstance(syn.get("synthesis"), str) and len(syn["synthesis"].strip()) > 0
    print(f"[10/10] Unified Synthesis         -> OK | composite_risk={composite_risk:.1f}/100")

    ana = load_unified_analytics()
    print(f"[PySpark] available={ana['available']} | engine={ana['engine']} | rows={ana['total_rows']}")
    print("\nSEMUA 10 TAHAP + ANALITIK PYSPARK BERHASIL DIEKSEKUSI!")


if __name__ == "__main__":
    main()
