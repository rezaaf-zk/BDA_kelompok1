"""
Pengujian Cepat Per Fungsi Inferensi, GDrive Auto-Loader, Analitik, & Modul UI (Kelompok 1)
Jalankan dengan: python test_models.py
"""
import io
from PIL import Image

from src.inference_engine import (
    DEFAULT_GDRIVE_FILE_IDS,
    GDRIVE_SECRET_KEY_MAP,
    LARGE_CLOUD_SKIP_FILES,
    _extract_gdrive_id,
    _get_gdrive_ref,
    _lex_c_code,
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
from src import ui_theme


def _assert_stage_contract(name: str, res: dict) -> None:
    for key in ("mode", "prediction", "confidence", "risk_score", "detail"):
        assert key in res, f"{name}: key '{key}' hilang"
    assert 0.0 <= float(res["confidence"]) <= 1.0, f"{name}: confidence di luar [0, 1]"
    assert 0.0 <= float(res["risk_score"]) <= 1.0, f"{name}: risk_score di luar [0, 1]"


def main() -> None:
    code = "void f(char *s) { char b[16]; strcpy(b, s); }"
    toks = _lex_c_code(code)
    assert "strcpy" in toks and len(toks) > 0, "C lexer gagal"

    png_bytes = bytes_to_malevis_rgb(code.encode("utf-8"), size=224)
    img = Image.open(io.BytesIO(png_bytes))
    assert img.size == (224, 224) and img.mode == "RGB", "Ukuran/mode byte-plot salah"

    # Verifikasi pemetaan GDrive loader
    assert _extract_gdrive_id("https://drive.google.com/file/d/12kjyY8tj6MRgF_mzb3jvt5qLzW7PVCIo/view?usp=sharing") == "12kjyY8tj6MRgF_mzb3jvt5qLzW7PVCIo"
    for fname, skey in GDRIVE_SECRET_KEY_MAP.items():
        assert skey in DEFAULT_GDRIVE_FILE_IDS, f"Default GDrive ID belum ada untuk {fname} ({skey})"
        assert len(_get_gdrive_ref(skey)) > 10, f"GDrive ref kosong untuk {skey}"
    assert "best_model_websrc.pt" in LARGE_CLOUD_SKIP_FILES

    r1 = infer_stage1_vdisc(code)
    _assert_stage_contract("Stage 1 VDISC", r1)

    r2 = infer_stage2_malevis(png_bytes, stage1_risk=r1["risk_score"])
    _assert_stage_contract("Stage 2 MaleVis", r2)

    r3 = infer_stage3_unified_bug({"WMC": 26, "CBO": 14, "RFC": 48, "LLOC": 240, "McCC": 11})
    _assert_stage_contract("Stage 3 Unified Bug", r3)

    r4 = infer_stage4_technical_debt(
        {"CRITICAL_VIOLATIONS": 3, "MAJOR_VIOLATIONS": 11, "COGNITIVE_COMPLEXITY": 34, "VULNERABILITIES": 2, "CODE_SMELLS": 22, "SQALE_INDEX": 240},
        stage3_risk=r3["risk_score"],
    )
    _assert_stage_contract("Stage 4 Technical Debt", r4)

    issue = "Critical memory leak and crash in buffer parser"
    r5 = infer_stage5_ticket_tagger(issue)
    _assert_stage_contract("Stage 5 Ticket Tagger", r5)

    r6 = infer_stage6_rafli_text(issue, stage5_tag=r5["prediction"])
    _assert_stage_contract("Stage 6 Rafli Text", r6)

    r7 = infer_stage7_arxiv(issue)
    _assert_stage_contract("Stage 7 arXiv", r7)

    r8 = infer_stage8_webscreenshots(png_bytes)
    _assert_stage_contract("Stage 8 WebScreenshots", r8)

    r9 = infer_stage9_websrc(png_bytes, "<table><tr><th>Status</th><td>Aktif</td></tr></table>", "Apa status?")
    _assert_stage_contract("Stage 9 WebSRC", r9)

    ana = load_unified_analytics()
    assert ana["available"] is True and ana["num_files"] == 9 and ana["total_rows"] > 0, "PySpark analytics belum terbaca lengkap"

    assert hasattr(ui_theme, "inject_anti_slop_theme") and hasattr(ui_theme, "PALETTE")
    print("SEMUA UNIT TEST 9 MODEL, GDRIVE LOADER, PYSPARK (9 PARQUET), DAN UI LOLOS!")


if __name__ == "__main__":
    main()
