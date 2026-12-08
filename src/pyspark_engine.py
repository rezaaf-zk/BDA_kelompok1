# src/pyspark_engine.py
"""PySpark engine — loads unified parquet, computes aggregations, provides Pandas fallback."""
from __future__ import annotations
import os
import traceback
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np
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
        self.engine: str = "unknown"          # "pyspark" | "pandas" | "unavailable"
        self.schema_str: str = ""
        self.total_records: int = 0
        self.df_summary: Optional[pd.DataFrame] = None   # per member+modality summary
        self.df_risk_dist: Optional[pd.DataFrame] = None # risk/priority distribution
        self.df_label_dist: Optional[pd.DataFrame] = None# top-10 predicted_label dist
        self.df_sample: Optional[pd.DataFrame] = None    # up to 500 rows
        self.error: str = ""


@st.cache_resource(show_spinner=False)
def load_spark_data(parquet_path: str = PARQUET_PATH) -> SparkResult:
    """Load unified parquet using PySpark, fall back to Pandas if JVM unavailable."""
    result = SparkResult()
    abs_path = str(Path(parquet_path).resolve())

    if not Path(parquet_path).exists():
        result.engine = "unavailable"
        result.error = f"Direktori parquet tidak ditemukan: {parquet_path}"
        return result

    # --- Try PySpark ---
    try:
        from pyspark.sql import SparkSession
        import pyspark.sql.functions as F

        spark = (
            SparkSession.builder
            .master("local[2]")
            .appName("KelompokBDA")
            .config("spark.driver.memory", "512m")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", "4")
            .getOrCreate()
        )
        spark.sparkContext.setLogLevel("ERROR")

        df = spark.read.parquet(abs_path)

        # Schema treeString
        try:
            result.schema_str = df._jdf.schema().treeString()
        except Exception:
            result.schema_str = str(df.schema)

        result.total_records = df.count()

        # 1. Summary per member & modality
        df_summary = (
            df.groupBy("member_name", "modality")
            .agg(
                F.count("record_id").alias("total_records"),
                F.round(F.avg("confidence_score"), 4).alias("avg_confidence"),
                F.round(
                    F.sum(F.when(F.col("is_correct") == True, 1).otherwise(0)).cast("double")
                    / F.sum(F.when(F.col("is_correct").isNotNull(), 1).otherwise(0)).cast("double")
                    * 100,
                    2
                ).alias("accuracy_pct"),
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
        from pyspark.sql.window import Window
        w = Window.partitionBy("member_name", "modality").orderBy(F.desc("cnt"))
        df_label = (
            df.groupBy("member_name", "modality", "predicted_label")
            .agg(F.count("record_id").alias("cnt"))
            .withColumn("rank", F.rank().over(w))
            .filter(F.col("rank") <= 10)
            .drop("rank")
            .orderBy("member_name", "modality", F.desc("cnt"))
        )
        result.df_label_dist = df_label.toPandas()

        # 4. Interactive sample (max 500)
        result.df_sample = df.limit(500).toPandas()

        result.engine = "pyspark"
        return result

    except Exception as spark_exc:
        # --- Pandas fallback ---
        try:
            df_pd = pd.read_parquet(abs_path)
            result.engine = "pandas"
            result.schema_str = str(df_pd.dtypes.to_dict())
            result.total_records = len(df_pd)

            def _accuracy(grp: pd.DataFrame) -> float:
                valid = grp["is_correct"].dropna()
                if len(valid) == 0:
                    return float("nan")
                return round(valid.mean() * 100, 2)

            summary_rows = []
            for (mem, mod), grp in df_pd.groupby(["member_name", "modality"], dropna=False):
                summary_rows.append({
                    "member_name": mem,
                    "modality": mod,
                    "total_records": len(grp),
                    "avg_confidence": round(grp["confidence_score"].mean(), 4)
                        if "confidence_score" in grp else float("nan"),
                    "accuracy_pct": _accuracy(grp),
                })
            result.df_summary = pd.DataFrame(summary_rows)

            if "risk_or_priority" in df_pd.columns:
                result.df_risk_dist = (
                    df_pd.groupby(["member_name", "modality", "risk_or_priority"], dropna=False)
                    .size().reset_index(name="count")
                )

            if "predicted_label" in df_pd.columns:
                top10_parts = []
                for (mem, mod), grp in df_pd.groupby(["member_name", "modality"], dropna=False):
                    top = (
                        grp["predicted_label"].value_counts().head(10)
                        .reset_index()
                        .rename(columns={"index": "predicted_label", "predicted_label": "cnt", "count": "cnt"})
                    )
                    top.columns = ["predicted_label", "cnt"]
                    top["member_name"] = mem
                    top["modality"] = mod
                    top10_parts.append(top)
                if top10_parts:
                    result.df_label_dist = pd.concat(top10_parts, ignore_index=True)

            result.df_sample = df_pd.head(500)
            return result

        except Exception as pd_exc:
            result.engine = "unavailable"
            result.error = f"PySpark: {spark_exc}\nPandas: {pd_exc}"
            return result
