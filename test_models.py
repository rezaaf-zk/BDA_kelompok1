"""
test_models.py — Headless smoke test untuk semua 9 model inferensi Kelompok 1 BDA.

Jalankan dari root proyek:
    python test_models.py

Tidak memerlukan Streamlit aktif. Hasilnya dicetak ke terminal dengan ringkasan
PASS / FAIL / SKIP per model.
"""

from __future__ import annotations

import io
import json
import sys
import traceback
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Setup minimal: mock st.secrets & st.cache_resource agar bisa jalan headless
# ---------------------------------------------------------------------------

import types
import unittest.mock as mock

# Baca secrets.toml asli jika tersedia
_SECRETS_PATH = Path(".streamlit/secrets.toml")
_secrets_data: dict = {}
if _SECRETS_PATH.exists():
    try:
        import toml
        _secrets_data = toml.load(str(_SECRETS_PATH))
    except ImportError:
        # fallback manual parse jika toml belum terinstall
        import re as _re
        _section = None
        for line in _SECRETS_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            sec = _re.match(r"^\[(.+)\]$", line)
            if sec:
                _section = sec.group(1)
                _secrets_data[_section] = {}
            else:
                kv = _re.match(r'^(\w+)\s*=\s*"(.+)"$', line)
                if kv:
                    k, v = kv.group(1), kv.group(2)
                    if _section:
                        _secrets_data[_section][k] = v
                    else:
                        _secrets_data[k] = v

class _FakeSecrets:
    """Minimal mock untuk st.secrets."""
    def __getitem__(self, key):
        return _secrets_data[key]
    def get(self, key, default=None):
        return _secrets_data.get(key, default)
    def __contains__(self, key):
        return key in _secrets_data

# Pasang mock streamlit sebelum import apapun dari src/
_st_mock = types.ModuleType("streamlit")
_st_mock.secrets = _FakeSecrets()
_st_mock.cache_resource = lambda *a, **kw: (lambda f: f)  # no-op decorator
_st_mock.spinner = mock.MagicMock(return_value=mock.MagicMock(__enter__=lambda s,*a: s, __exit__=lambda s,*a: None))
_st_mock.warning = lambda msg: print(f"  [ST WARNING] {msg}")
_st_mock.error   = lambda msg: print(f"  [ST ERROR]   {msg}")
_st_mock.info    = lambda msg: print(f"  [ST INFO]    {msg}")
sys.modules["streamlit"] = _st_mock

# Sekarang aman import dari src/
sys.path.insert(0, str(Path(__file__).parent))
from src.inference_engine import (
    infer_reza_text,
    infer_reza_document,
    infer_reza_image,
    infer_rafli_text,
    infer_rafli_document,
    infer_rafli_image,
    infer_fahmud_text,
    infer_fahmud_document,
    infer_fahmud_image,
    get_rafli_image_meta,
    get_fahmud_image_meta,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

PASS   = "\033[32mPASS\033[0m"
FAIL   = "\033[31mFAIL\033[0m"
SKIP   = "\033[33mSKIP\033[0m"
WARN   = "\033[33mWARN\033[0m"

results: list[tuple[str, str, str]] = []  # (model_id, status, detail)


def run_test(model_id: str, fn, *args, expect_keys: list[str] | None = None):
    """
    Jalankan satu fungsi inferensi. Catat PASS/FAIL/SKIP.
    - SKIP : file model belum ada (key 'error' berisi 'not found')
    - WARN : file ada tapi ada 'error' lain (kemungkinan schema mismatch)
    - PASS : tidak ada 'error', dan semua expect_keys ada di hasil
    - FAIL : exception tak terduga
    """
    print(f"\n{'='*60}")
    print(f"  {model_id}")
    print(f"{'='*60}")
    try:
        result = fn(*args)
        if isinstance(result, dict) and "error" in result:
            msg = result["error"]
            if "not found" in msg.lower() or "files not" in msg.lower():
                print(f"  Status : {SKIP}  (file model belum ada)")
                print(f"  Detail : {msg}")
                results.append((model_id, "SKIP", msg))
                return
            else:
                print(f"  Status : {WARN}")
                print(f"  Detail : {msg}")
                results.append((model_id, "WARN", msg))
                return

        # Cek expect_keys
        if expect_keys:
            missing = [k for k in expect_keys if k not in result]
            if missing:
                print(f"  Status : {FAIL}")
                print(f"  Detail : Keys hilang dari output: {missing}")
                print(f"  Output : {result}")
                results.append((model_id, "FAIL", f"Missing keys: {missing}"))
                return

        print(f"  Status : {PASS}")
        # Cetak ringkasan hasil
        for k, v in result.items():
            if isinstance(v, dict):
                print(f"  {k}: {{...{len(v)} entries}}")
            elif isinstance(v, list) and len(v) > 3:
                print(f"  {k}: [{v[0]}, {v[1]}, ... ({len(v)} items)]")
            else:
                print(f"  {k}: {v}")
        results.append((model_id, "PASS", ""))
    except Exception as exc:
        print(f"  Status : {FAIL}")
        print(f"  Detail : {exc}")
        traceback.print_exc()
        results.append((model_id, "FAIL", str(exc)))


# ---------------------------------------------------------------------------
# Fungsi buat gambar PNG kecil (tidak perlu file eksternal)
# ---------------------------------------------------------------------------

def _make_dummy_png_bytes(width=224, height=224) -> bytes:
    """Buat PNG 224x224 warna solid dari PIL tanpa file eksternal."""
    from PIL import Image
    img = Image.new("RGB", (width, height), color=(128, 64, 32))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Model 1 — Reza Text: VDISC CNN+RF (Vulnerability Detection)
# ---------------------------------------------------------------------------

VDISC_VULNERABLE = """\
void processInput(char *data) {
    char buf[64];
    strcpy(buf, data);  // Buffer overflow!
    printf("Got: %s\\n", buf);
}"""

VDISC_SAFE = """\
void processInput(const char *data) {
    char buf[64];
    strncpy(buf, data, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = '\\0';
    printf("Got: %s\\n", buf);
}"""

run_test(
    "Model 1 — Reza Text / VDISC (Vulnerable code)",
    infer_reza_text,
    VDISC_VULNERABLE,
    expect_keys=["label", "probability", "threshold"],
)

run_test(
    "Model 1 — Reza Text / VDISC (Safe code)",
    infer_reza_text,
    VDISC_SAFE,
    expect_keys=["label", "probability", "threshold"],
)


# ---------------------------------------------------------------------------
# Model 2 — Reza Document: arXiv 11-class WideMLP
# ---------------------------------------------------------------------------

ARXIV_SAMPLE = (
    "Deep reinforcement learning for autonomous driving: "
    "a survey of recent advances in policy gradient methods "
    "and model-based approaches for complex traffic scenarios."
)

run_test(
    "Model 2 — Reza Document / arXiv 11-class",
    infer_reza_document,
    ARXIV_SAMPLE,
    expect_keys=["label", "confidence", "top5"],
)


# ---------------------------------------------------------------------------
# Model 3 — Reza Image: WebScreenshots 4-domain ConvNeXt-Tiny
# ---------------------------------------------------------------------------

run_test(
    "Model 3 — Reza Image / WebScreenshots 4-domain",
    infer_reza_image,
    _make_dummy_png_bytes(),
    expect_keys=["label", "confidence", "proba"],
)


# ---------------------------------------------------------------------------
# Model 4 — Rafli Text: BugHub bug report classifier
# ---------------------------------------------------------------------------

BUGHUB_SAMPLE = (
    "NullPointerException when calling getUserProfile() after logout. "
    "Steps to reproduce: 1) login 2) logout 3) click profile button. "
    "Expected: redirect to login. Actual: app crashes."
)

run_test(
    "Model 4 — Rafli Text / BugHub bug report",
    infer_rafli_text,
    BUGHUB_SAMPLE,
    expect_keys=["label", "confidence", "proba"],
)


# ---------------------------------------------------------------------------
# Model 5 — Rafli Document: Jira TAWOS resolution time regression
# ---------------------------------------------------------------------------

TAWOS_TITLE = "Login button unresponsive on mobile Safari"
TAWOS_DESC  = (
    "Users report that the login button does not respond on iOS Safari 16+. "
    "Clicking the button produces no action. "
    "Workaround: use Chrome mobile. Priority: High. Component: Auth."
)

run_test(
    "Model 5 — Rafli Document / Jira TAWOS regression",
    infer_rafli_document,
    TAWOS_TITLE,
    TAWOS_DESC,
    expect_keys=["days", "sla_class"],
)


# ---------------------------------------------------------------------------
# Model 6 — Rafli Image: UI Dark Pattern GBDT
# ---------------------------------------------------------------------------

# Ambil metadata dulu untuk tahu berapa fitur yang dibutuhkan
print(f"\n{'='*60}")
print("  Mengambil metadata Model 6 (Rafli Image) ...")
print(f"{'='*60}")
_rafli_img_meta = get_rafli_image_meta()
_n_rafli_features = len(_rafli_img_meta.get("feature_columns", []))
_rafli_medians    = _rafli_img_meta.get("feature_medians", {})

if _n_rafli_features > 0:
    # Pakai median sebagai input default lalu ubah beberapa nilai
    _feat_cols  = _rafli_img_meta["feature_columns"]
    _feat_array = np.array([
        float(_rafli_medians.get(col, 0.5)) for col in _feat_cols
    ], dtype=np.float64)
    # Sedikit gangguan agar tidak seluruhnya median
    _feat_array[0] *= 1.2
    if len(_feat_array) > 1:
        _feat_array[1] *= 0.8
    print(f"  Info: {_n_rafli_features} fitur terdeteksi, menggunakan median+gangguan")
    run_test(
        "Model 6 — Rafli Image / UI Dark Pattern (from medians)",
        infer_rafli_image,
        _feat_array,
        expect_keys=["label", "confidence", "proba"],
    )
elif Path("models/rafli/rafli_image_dpdgpt_gbdt_model.joblib").exists():
    # File ada tapi metadata kosong — coba dengan 58 zeros (ukuran DPDGPT default)
    print("  Info: metadata kosong, mencoba dengan vektor 58 zeros")
    run_test(
        "Model 6 — Rafli Image / UI Dark Pattern (58 zeros fallback)",
        infer_rafli_image,
        np.zeros(58, dtype=np.float64),
        expect_keys=["label", "confidence", "proba"],
    )
else:
    print(f"  Status : {SKIP}  (file model belum ada)")
    results.append(("Model 6 — Rafli Image / UI Dark Pattern", "SKIP", "file not found"))


# ---------------------------------------------------------------------------
# Model 7 — Fahmud Text: Jira Severity LSTM
# ---------------------------------------------------------------------------

JIRA_CRITICAL = (
    "CRITICAL: Production database connection pool exhausted. "
    "All API endpoints returning 500 errors. "
    "Service completely down. Immediate rollback required."
)

JIRA_MINOR = (
    "Minor UI issue: tooltip text on the settings page is slightly misaligned "
    "on 4K displays. Does not affect functionality."
)

run_test(
    "Model 7 — Fahmud Text / Jira Severity LSTM (Critical)",
    infer_fahmud_text,
    JIRA_CRITICAL,
    expect_keys=["label", "confidence", "proba"],
)

run_test(
    "Model 7 — Fahmud Text / Jira Severity LSTM (Minor)",
    infer_fahmud_text,
    JIRA_MINOR,
    expect_keys=["label", "confidence", "proba"],
)


# ---------------------------------------------------------------------------
# Model 8 — Fahmud Document: DocMine LDA topic modeling
# ---------------------------------------------------------------------------

LDA_SAMPLE = """\
# My Python Data Processing Library

A fast and memory-efficient library for processing large-scale CSV and JSON
datasets using pandas and numpy. Features include batch processing, streaming
parsers, and automatic schema inference. Compatible with Python 3.9+.

## Installation
pip install my-data-lib

## Usage
from my_data_lib import DataPipeline
pipeline = DataPipeline(batch_size=1000)
pipeline.load('data.csv').transform().export('output.parquet')
"""

run_test(
    "Model 8 — Fahmud Document / DocMine LDA topic modeling",
    infer_fahmud_document,
    LDA_SAMPLE,
    expect_keys=["dominant_topic", "topic_distribution", "top_keywords"],
)


# ---------------------------------------------------------------------------
# Model 9 — Fahmud Image: RICO Mobile UI Clustering
# ---------------------------------------------------------------------------

print(f"\n{'='*60}")
print("  Mengambil metadata Model 9 (Fahmud Image) ...")
print(f"{'='*60}")
_fahmud_img_meta = get_fahmud_image_meta()
_n_fahmud_features = _fahmud_img_meta.get("n_features_in", 0)

if _n_fahmud_features > 0:
    print(f"  Info: {_n_fahmud_features} fitur dibutuhkan, {_fahmud_img_meta.get('n_pca_components')} PCA components")
    # Buat vektor fitur random dengan distribusi normal (lebih realistis dari zeros)
    rng = np.random.default_rng(42)
    _rico_features = rng.standard_normal(_n_fahmud_features).astype(np.float64)
    run_test(
        "Model 9 — Fahmud Image / RICO K-Means clustering",
        infer_fahmud_image,
        _rico_features,
        expect_keys=["cluster_k2", "cluster_k28", "dist_k2", "dist_k28"],
    )
elif Path("models/fahmud/standard_scaler.pkl").exists():
    # File ada tapi metadata kosong — coba dengan 2048 zeros (ResNet-50 feature map default)
    print("  Info: metadata kosong, mencoba dengan vektor 2048 zeros")
    run_test(
        "Model 9 — Fahmud Image / RICO K-Means (2048 fallback)",
        infer_fahmud_image,
        np.zeros(2048, dtype=np.float64),
        expect_keys=["cluster_k2", "cluster_k28"],
    )
else:
    print(f"  Status : {SKIP}  (file model belum ada)")
    results.append(("Model 9 — Fahmud Image / RICO K-Means clustering", "SKIP", "file not found"))


# ---------------------------------------------------------------------------
# Ringkasan Final
# ---------------------------------------------------------------------------

print(f"\n{'='*60}")
print("  RINGKASAN PENGUJIAN")
print(f"{'='*60}")

counts = {"PASS": 0, "FAIL": 0, "SKIP": 0, "WARN": 0}
for model_id, status, detail in results:
    color = {"PASS": "\033[32m", "FAIL": "\033[31m", "SKIP": "\033[33m", "WARN": "\033[33m"}[status]
    reset = "\033[0m"
    suffix = f" — {detail}" if detail and status not in ("PASS",) else ""
    print(f"  {color}{status}{reset}  {model_id}{suffix}")
    counts[status] += 1

total = sum(counts.values())
print(f"\n  Total : {total} tes")
print(f"  PASS  : {counts['PASS']}")
print(f"  WARN  : {counts['WARN']}")
print(f"  SKIP  : {counts['SKIP']}  (file model belum disalin dari Drive)")
print(f"  FAIL  : {counts['FAIL']}")

if counts["FAIL"] > 0:
    print("\n  ⚠  Ada model yang FAIL — periksa traceback di atas.")
    sys.exit(1)
elif counts["SKIP"] == total:
    print("\n  ℹ  Semua SKIP — salin folder models/ dari Drive dulu.")
else:
    print("\n  ✓  Tidak ada kegagalan keras.")
