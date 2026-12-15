"""
PySpark Single-Load Engine (Kelompok 1 — v2 Sequential 9-Model Pipeline)
Memuat 9 file Parquet terstandar (11 kolom) dalam satu panggilan spark.read.parquet(),
dengan fallback Pandas otomatis untuk lingkungan RAM terbatas seperti Streamlit Cloud.
"""
from __future__ import annotations
from pathlib import Path
from typing import Dict, Any, Optional
import pandas as pd
import streamlit as st

UNIFIED_DIR = Path("rag_store/pyspark_unified")


@st.cache_data(ttl=600, show_spinner=False)
def load_unified_analytics(parquet_dir: str = str(UNIFIED_DIR)) -> Dict[str, Any]:
    p = Path(parquet_dir)
    if not p.exists() or not list(p.glob("*.parquet")):
        return {
            "available": False,
            "engine": "none",
            "total_rows": 0,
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
        parts = [pd.read_parquet(fp) for fp in sorted(p.glob("*.parquet"))]
        df_all = pd.concat(parts, ignore_index=True)

    df_all["confidence_score"] = pd.to_numeric(df_all["confidence_score"], errors="coerce").fillna(0.0)
    df_all["is_correct"] = df_all["is_correct"].astype(bool)

    summary = (
        df_all.groupby(["member_name", "modality", "platform_domain"], as_index=False)
        .agg(
            total_records=("record_id", "count"),
            accuracy_pct=("is_correct", lambda s: round(float(s.mean() * 100.0), 2)),
            avg_confidence=("confidence_score", lambda s: round(float(s.mean()), 4)),
        )
        .sort_values(["member_name", "modality"])
        .reset_index(drop=True)
    )

    return {
        "available": True,
        "engine": engine_used,
        "total_rows": int(len(df_all)),
        "num_files": len(list(p.glob("*.parquet"))),
        "df_all": df_all,
        "summary_by_dataset": summary,
    }
