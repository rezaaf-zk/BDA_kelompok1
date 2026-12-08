# src/pyspark_engine.py
"""PySpark engine — loads unified parquet in a single read, computes aggregations, and provides Pandas fallback."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st

PARQUET_PATH = "rag_store/pyspark_unified"

SCHEMA_COLS = [
    "record_id", "member_name", "member_nim", "modality",
    "platform_domain", "actual_label", "predicted_label",
    "confidence_score", "risk_or_priority", "is_correct", "summary_text",
]


class SparkResult:
    """Container for all PySpark-computed aggregations."""

    def __init__(self):
        self.engine: str = "unknown"                     # "pyspark" | "pandas" | "unavailable"
        self.schema_str: str = ""
        self.total_records: int = 0
        self.df_summary: Optional[pd.DataFrame] = None   # per member+modality summary
        self.df_risk_dist: Optional[pd.DataFrame] = None # risk/priority distribution
        self.df_label_dist: Optional[pd.DataFrame] = None# top-10 predicted_label dist
        self.df_sample: Optional[pd.DataFrame] = None    # stratified sample up to ~500 rows
        self.error: str = ""
        self.fallback_reason: str = ""


@st.cache_resource(show_spinner=False)
def load_spark_data(parquet_path: str = PARQUET_PATH) -> SparkResult:
    """Load unified parquet using PySpark single-load, fall back to Pandas if JVM unavailable."""
    result = SparkResult()
    dir_path = Path(parquet_path)

    if not dir_path.exists():
        result.engine = "unavailable"
        result.error = f"Direktori parquet tidak ditemukan: {parquet_path}"
        return result

    parquet_files = sorted(dir_path.glob("*.parquet"))
    if not parquet_files:
        result.engine = "unavailable"
        result.error = f"Tidak ada file .parquet di dalam: {parquet_path}"
        return result

    abs_path = str(dir_path.resolve())

    # --- 1. Try PySpark Single-Load (Poin 6) ---
    spark = None
    df = None
    try:
        from pyspark.sql import SparkSession
        import pyspark.sql.functions as F
        from pyspark.sql.window import Window

        spark = (
            SparkSession.builder
            .master("local[2]")
            .appName("Kelompok1BDA")
            .config("spark.driver.memory", "512m")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", "4")
            .getOrCreate()
        )
        spark.sparkContext.setLogLevel("ERROR")

        # Single-load seluruh partisi 9 modalitas dalam satu panggilan
        df = spark.read.parquet(abs_path)
        df.cache()

        try:
            result.schema_str = df._jdf.schema().treeString()
        except Exception:
            result.schema_str = str(df.schema)

        result.total_records = int(df.count())

        # 1. Summary per member & modality (F.avg otomatis abaikan NULL -> anti divide-by-zero)
        df_summary = (
            df.groupBy("member_name", "modality")
            .agg(
                F.count("record_id").alias("total_records"),
                F.round(F.avg("confidence_score"), 4).alias("avg_confidence"),
                F.round(F.avg(F.col("is_correct").cast("double")) * 100.0, 2).alias("accuracy_pct"),
            )
            .orderBy("member_name", "modality")
        )
        result.df_summary = df_summary.toPandas()

        # 2. Risk/priority distribution
        df_risk = (
            df.groupBy("member_name", "modality", "risk_or_priority")
            .agg(F.count("record_id").alias("count"))
            .orderBy("member_name", "modality", F.desc("count"))
        )
        result.df_risk_dist = df_risk.toPandas()

        # 3. Top-10 predicted_label per member+modality
        w_lbl = Window.partitionBy("member_name", "modality").orderBy(F.desc("cnt"))
        df_label = (
            df.groupBy("member_name", "modality", "predicted_label")
            .agg(F.count("record_id").alias("cnt"))
            .withColumn("rn", F.row_number().over(w_lbl))
            .filter(F.col("rn") <= 10)
            .drop("rn")
            .orderBy("member_name", "modality", F.desc("cnt"))
        )
        result.df_label_dist = df_label.toPandas()

        # 4. Stratified sample (~55 baris per member+modality -> total ~495 baris mewakili 9 dataset)
        w_samp = Window.partitionBy("member_name", "modality").orderBy("record_id")
        df_sample = (
            df.withColumn("_rn", F.row_number().over(w_samp))
            .filter(F.col("_rn") <= 55)
            .drop("_rn")
            .limit(500)
        )
        result.df_sample = df_sample.toPandas()

        result.engine = "pyspark"
        return result

    except Exception as spark_exc:
        result.fallback_reason = str(spark_exc)

        # --- 2. Pandas fallback ---
        try:
            df_pd = pd.concat([pd.read_parquet(p) for p in parquet_files], ignore_index=True)
            result.engine = "pandas"
            result.schema_str = "\n".join(f" |-- {c}: {t}" for c, t in df_pd.dtypes.items())
            result.total_records = len(df_pd)

            def _accuracy(grp: pd.DataFrame) -> float:
                if "is_correct" not in grp.columns:
                    return float("nan")
                valid = grp["is_correct"].dropna()
                if len(valid) == 0:
                    return float("nan")
                return round(float(valid.astype(float).mean()) * 100.0, 2)

            summary_rows = []
            for (mem, mod), grp in df_pd.groupby(["member_name", "modality"], dropna=False):
                summary_rows.append({
                    "member_name": mem,
                    "modality": mod,
                    "total_records": int(len(grp)),
                    "avg_confidence": round(float(grp["confidence_score"].mean()), 4)
                    if "confidence_score" in grp.columns else float("nan"),
                    "accuracy_pct": _accuracy(grp),
                })
            result.df_summary = (
                pd.DataFrame(summary_rows)
                .sort_values(["member_name", "modality"])
                .reset_index(drop=True)
            )

            if "risk_or_priority" in df_pd.columns:
                result.df_risk_dist = (
                    df_pd.groupby(["member_name", "modality", "risk_or_priority"], dropna=False)
                    .size()
                    .reset_index(name="count")
                    .sort_values(["member_name", "modality", "count"], ascending=[True, True, False])
                    .reset_index(drop=True)
                )

            if "predicted_label" in df_pd.columns:
                top10_parts = []
                for (mem, mod), grp in df_pd.groupby(["member_name", "modality"], dropna=False):
                    vc = grp["predicted_label"].value_counts().head(10)
                    top = pd.DataFrame({
                        "member_name": mem,
                        "modality": mod,
                        "predicted_label": vc.index.astype(str),
                        "cnt": vc.values.astype(int),
                    })
                    top10_parts.append(top)
                if top10_parts:
                    result.df_label_dist = pd.concat(top10_parts, ignore_index=True)

            # Stratified sample agar 9 dataset terwakili di tabel preview
            samp_parts = [
                grp.head(55) for _, grp in df_pd.groupby(["member_name", "modality"], dropna=False)
            ]
            result.df_sample = (
                pd.concat(samp_parts, ignore_index=True).head(500)
                if samp_parts else df_pd.head(500)
            )
            return result

        except Exception as pd_exc:
            result.engine = "unavailable"
            result.error = f"PySpark: {spark_exc}\nPandas: {pd_exc}"
            return result

    finally:
        # Bebaskan RAM JVM segera setelah semua DataFrame Pandas selesai dikumpulkan
        if df is not None:
            try:
                df.unpersist()
            except Exception:
                pass
        if spark is not None:
            try:
                spark.stop()
            except Exception:
                pass