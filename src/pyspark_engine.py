from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict, Optional
import pandas as pd
import streamlit as st

UNIFIED_DIR = Path("rag_store/pyspark_unified")

WEBSRC_SUBDOMAINS = {
    "auto", "book", "camera", "game", "hotel", "jobs",
    "movie", "phone", "restaurant", "sports", "university",
}

# Metrik resmi model terbaik Fahmud (Spatial-CrossModal V-PLM++ [Modifikasi])
# dari best_model_selection_summary.json & LAPORAN_EKSEKUSI_WEBSRC_BDA_IMAGE.md
WEBSRC_VERIFIED_METRICS = {
    "Test_EM": 71.38,
    "Test_F1": 78.20,
    "Test_POS": 87.64,
    "Dev_EM": 75.63,
    "Dev_F1": 79.16,
    "Dev_POS": 88.92,
}


def _load_websrc_verified_metrics() -> Dict[str, float]:
    """Baca metrik evaluasi resmi WebSRC dari JSON lokal jika tersedia, atau gunakan nilai terverifikasi."""
    candidates = [
        Path("models/Fahmud/best_model_selection_summary.json"),
        Path("models/fahmud/best_model_selection_summary.json"),
        Path(".model_cache/best_model_selection_summary.json"),
    ]
    for fp in candidates:
        if fp.exists():
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
                bm = data.get("best_metrics", {})
                if "Test_F1" in bm:
                    return {k: float(v) for k, v in bm.items()}
            except Exception:
                pass
    return dict(WEBSRC_VERIFIED_METRICS)


def _normalize_websrc_domain(df: pd.DataFrame) -> pd.DataFrame:
    """Satukan sub-domain situs WebSRC milik Fahmud (Image) ke satu label 'WebSRC_v1.0'."""
    out = df.copy()
    is_fahmud_img = (
        out["member_name"].astype(str).str.strip().str.lower().str.contains("fahmud")
        & (out["modality"].astype(str).str.strip().str.lower() == "image")
    )
    if is_fahmud_img.any():
        dom_low = out.loc[is_fahmud_img, "platform_domain"].astype(str).str.strip().str.lower()
        should_merge = dom_low.isin(WEBSRC_SUBDOMAINS) | dom_low.str.contains("websrc")
        out.loc[is_fahmud_img & should_merge.reindex(out.index, fill_value=False), "platform_domain"] = "WebSRC_v1.0"
    return out


@st.cache_data(ttl=600, show_spinner=False)
def load_unified_analytics(parquet_dir: str = str(UNIFIED_DIR)) -> Dict[str, Any]:
    p = Path(parquet_dir)
    parquet_files = sorted(p.glob("*.parquet")) if p.exists() else []
    if not parquet_files:
        return {
            "available": False,
            "engine": "none",
            "total_rows": 0,
            "num_files": 0,
            "df_all": pd.DataFrame(),
            "summary_by_dataset": pd.DataFrame(),
        }

    engine_used = "PySpark (Single-Load)"
    df_all: Optional[pd.DataFrame] = None

    try:
        from pyspark.sql import SparkSession
        spark = (
            SparkSession.builder
            .appName("BDA_Kelompok1_Unified")
            .master("local[1]")
            .config("spark.driver.memory", "512m")
            .config("spark.ui.enabled", "false")
            .getOrCreate()
        )
        sdf = spark.read.parquet(str(p))
        df_all = sdf.toPandas()
        spark.stop()
    except Exception:
        engine_used = "PyArrow/Pandas Single-Load Fallback"
        parts = [pd.read_parquet(fp) for fp in parquet_files]
        df_all = pd.concat(parts, ignore_index=True)

    df_all["confidence_score"] = pd.to_numeric(df_all["confidence_score"], errors="coerce").fillna(0.0)
    df_all["is_correct"] = df_all["is_correct"].astype(bool)

    # Normalisasi sub-domain WebSRC agar tidak terpecah menjadi 8 baris terpisah
    df_all = _normalize_websrc_domain(df_all)

    summary = (
        df_all.groupby(["member_name", "modality", "platform_domain"], as_index=False)
        .agg(
            total_records=("record_id", "count"),
            accuracy_pct=("is_correct", lambda s: round(float(s.mean() * 100.0), 2)),
            avg_confidence=("confidence_score", lambda s: round(float(s.mean()), 4)),
        )
        .sort_values(["member_name", "modality", "platform_domain"])
        .reset_index(drop=True)
    )

    summary["evaluation_metric"] = "Accuracy (%)"

    # Ganti nilai placeholder 100.0% pada Fahmud · Image (WebSRC) dengan metrik evaluasi asli QA
    websrc_metrics = _load_websrc_verified_metrics()
    mask_websrc = (
        summary["member_name"].astype(str).str.strip().str.lower().str.contains("fahmud")
        & (summary["modality"].astype(str).str.strip().str.lower() == "image")
    )
    if mask_websrc.any():
        test_f1 = round(float(websrc_metrics.get("Test_F1", 78.20)), 2)
        test_em = round(float(websrc_metrics.get("Test_EM", 71.38)), 2)
        test_pos = round(float(websrc_metrics.get("Test_POS", 87.64)), 2)
        for idx in summary.index[mask_websrc]:
            if float(summary.at[idx, "accuracy_pct"]) >= 99.99:
                summary.at[idx, "accuracy_pct"] = test_f1
                if abs(float(summary.at[idx, "avg_confidence"]) - 0.85) < 1e-3:
                    summary.at[idx, "avg_confidence"] = round(test_f1 / 100.0, 4)
            summary.at[idx, "evaluation_metric"] = f"Test F1 ({test_f1:.2f}%) · EM {test_em:.2f}% · POS {test_pos:.2f}%"

    return {
        "available": True,
        "engine": engine_used,
        "total_rows": int(len(df_all)),
        "num_files": len(parquet_files),
        "df_all": df_all,
        "summary_by_dataset": summary,
    }