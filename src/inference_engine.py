# src/inference_engine.py
"""Lazy-loading inference engine for all 9 Kelompok 1 BDA models."""
from __future__ import annotations

import io
import json
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st

MODEL_CACHE = Path(".model_cache")


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------

def ensure_weight_file(local_path: str, secret_key: str) -> Optional[str]:
    """
    Resolve a model weight file:
    1. Check models/ local path
    2. Check .model_cache/
    3. Download via gdown using URL from secrets
    Returns resolved path string, or None on failure.
    """
    local = Path(local_path)
    if local.exists():
        return str(local)

    cached = MODEL_CACHE / local.name
    if cached.exists():
        return str(cached)

    try:
        url = str(st.secrets["model_urls"][secret_key]).strip()
        if not url or "ID_FILE" in url:
            st.warning(
                f"URL model {secret_key} belum dikonfigurasi di secrets.toml. "
                f"Tambahkan URL Google Drive yang valid di bagian [model_urls]."
            )
            return None
    except (KeyError, FileNotFoundError):
        st.warning(
            f"Kunci model_urls.{secret_key} tidak ditemukan di secrets.toml. "
            f"Tambahkan entri tersebut dengan URL Google Drive yang valid."
        )
        return None

    MODEL_CACHE.mkdir(parents=True, exist_ok=True)
    target = str(MODEL_CACHE / local.name)
    try:
        import gdown
        import inspect as _inspect

        with st.spinner(f"Mengunduh model {local.name} dari Google Drive..."):
            sig = _inspect.signature(gdown.download)
            if "fuzzy" in sig.parameters:
                # gdown < 5.x
                gdown.download(url=url, output=target, fuzzy=True, quiet=True)
            else:
                # gdown >= 6.x: fuzzy dihapus, URL Google Drive sudah diparse otomatis
                gdown.download(url=url, output=target, quiet=True)

        if Path(target).exists():
            return target
        st.error(f"Unduhan selesai tetapi file tidak ditemukan di {target}.")
        return None
    except Exception as e:
        st.error(f"Gagal mengunduh {local.name}: {e}")
        return None


def _safe_torch_load(path: str):
    """Load PyTorch checkpoint safely across PyTorch 2.x versions."""
    import torch
    torch.set_num_threads(2)
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _unwrap_state_dict(obj: Any) -> Dict[str, Any]:
    """Extract raw state_dict and strip optional 'module.' DataParallel prefix."""
    sd = obj
    if isinstance(sd, dict):
        for k in ("model_state_dict", "state_dict"):
            if k in sd and isinstance(sd[k], dict):
                sd = sd[k]
                break
        sd = {
            (k[7:] if k.startswith("module.") else k): v
            for k, v in sd.items()
        }
    return sd


def _load_pkl_or_joblib(path: str):
    """Load .pkl/.joblib reliably regardless of whether saved by joblib or pickle."""
    import joblib
    try:
        return joblib.load(path)
    except Exception:
        with open(path, "rb") as f:
            return pickle.load(f)


# ---------------------------------------------------------------------------
# Model 1 - Reza Text: VDISC CNN+RF vulnerability classifier
# ---------------------------------------------------------------------------

@st.cache_resource(max_entries=2, show_spinner=False)
def _load_vdisc_models():
    import joblib
    artifact_path = "models/Reza/vdisc_cnn_rf_artifact.joblib"
    extractor_path = "models/Reza/vdisc_cnn_extractor.pt"
    if not Path(artifact_path).exists() or not Path(extractor_path).exists():
        return None, None, None, None, 500

    bundle = joblib.load(artifact_path)

    # Cari objek Random Forest / classifier dengan predict_proba
    clf = None
    if isinstance(bundle, dict):
        for k in ("rf_model", "classifier", "rf", "random_forest", "model"):
            if k in bundle and hasattr(bundle[k], "predict_proba"):
                clf = bundle[k]
                break
        if clf is None:
            for v in bundle.values():
                if hasattr(v, "predict_proba"):
                    clf = v
                    break
    elif hasattr(bundle, "predict_proba"):
        clf = bundle

    # Cari threshold optimal & vocabulary tokenisasi
    threshold = 0.2904
    word2idx: Dict[str, int] = {}
    max_len = 500
    if isinstance(bundle, dict):
        for tk in ("best_threshold", "optimal_threshold", "threshold"):
            if tk in bundle and bundle[tk] is not None:
                threshold = float(bundle[tk])
                break
        for vk in ("word2idx", "vocab", "token2idx", "stoi", "vocabulary"):
            if isinstance(bundle.get(vk), dict):
                word2idx = bundle[vk]
                break
        max_len = int(bundle.get("max_len", bundle.get("seq_len", 500)))

    cnn_raw = _safe_torch_load(extractor_path)
    return clf, cnn_raw, threshold, word2idx, max_len


def infer_reza_text(code: str) -> Dict[str, Any]:
    """VDISC CNN+RF: predict vulnerability in C/C++ code."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    clf, cnn_raw, threshold, word2idx, max_len = _load_vdisc_models()
    if clf is None or cnn_raw is None:
        return {"error": "Model files not found at models/Reza/"}

    try:
        tok_pattern = re.compile(
            r"[A-Za-z_][A-Za-z0-9_]*|\d+|==|!=|<=|>=|->|&&|\|\||[^\s]"
        )
        toks = tok_pattern.findall(code)[:max_len]
        pad_id = int(word2idx.get("<PAD>", word2idx.get("<pad>", 0))) if word2idx else 0
        unk_id = int(word2idx.get("<UNK>", word2idx.get("<unk>", 1))) if word2idx else 1

        arr = np.full((1, max_len), pad_id, dtype=np.int64)
        if word2idx:
            ids = [int(word2idx.get(t, unk_id)) for t in toks]
        else:
            ids = [ord(c) % 128 for c in code[:max_len]]
        arr[0, :len(ids)] = ids
        x_ids = torch.from_numpy(arr)

        with torch.no_grad():
            if isinstance(cnn_raw, nn.Module):
                cnn_raw.eval()
                feat = cnn_raw(x_ids)
                if isinstance(feat, (tuple, list)):
                    feat = feat[0]
                features = feat.detach().cpu().numpy()
            else:
                sd = _unwrap_state_dict(cnn_raw)
                emb_key = next(
                    (k for k in sd if "emb" in k.lower() and k.endswith(".weight")),
                    None,
                )
                if emb_key is None:
                    return {"error": "Embedding weight tidak ditemukan pada vdisc_cnn_extractor.pt."}

                vocab_lim = sd[emb_key].shape[0]
                x_ids = x_ids.clamp(0, vocab_lim - 1)
                h = F.embedding(x_ids, sd[emb_key]).transpose(1, 2)  # [1, E, L]

                conv_prefixes = [
                    k[:-7] for k in sd if k.endswith(".weight") and sd[k].ndim == 3
                ]
                lin_prefixes = [
                    k[:-7]
                    for k in sd
                    if k.endswith(".weight") and sd[k].ndim == 2 and k != emb_key
                ]
                expected_dim = int(getattr(clf, "n_features_in_", 0))

                if len(conv_prefixes) == 1:
                    p = conv_prefixes[0]
                    c_out = F.relu(F.conv1d(h, sd[f"{p}.weight"], sd.get(f"{p}.bias")))
                    feat = c_out.max(dim=2).values
                elif len(conv_prefixes) > 1:
                    in_chs = {sd[f"{p}.weight"].shape[1] for p in conv_prefixes}
                    if len(in_chs) == 1 and next(iter(in_chs)) == h.shape[1]:
                        # Parallel multi-kernel Conv1D
                        pooled = [
                            F.relu(F.conv1d(h, sd[f"{p}.weight"], sd.get(f"{p}.bias"))).max(dim=2).values
                            for p in conv_prefixes
                        ]
                        feat = torch.cat(pooled, dim=1)
                    else:
                        # Sequential Conv1D
                        cur = h
                        for p in conv_prefixes:
                            cur = F.relu(F.conv1d(cur, sd[f"{p}.weight"], sd.get(f"{p}.bias")))
                        feat = cur.max(dim=2).values
                else:
                    feat = h.max(dim=2).values

                # Terapkan Linear layer tambahan bila dimensi belum cocok dengan input RF
                for p in lin_prefixes:
                    if expected_dim and feat.shape[1] == expected_dim:
                        break
                    w = sd[f"{p}.weight"]
                    if w.shape[1] == feat.shape[1]:
                        feat = F.relu(F.linear(feat, w, sd.get(f"{p}.bias")))

                features = feat.detach().cpu().numpy()

        proba = clf.predict_proba(features)[0]
        prob_vulnerable = float(proba[1]) if len(proba) > 1 else float(proba[0])
        label = "Vulnerable" if prob_vulnerable >= threshold else "Safe"
        return {
            "label": label,
            "probability": prob_vulnerable,
            "threshold": threshold,
            "proba_safe": 1.0 - prob_vulnerable,
            "proba_vulnerable": prob_vulnerable,
        }
    except Exception as e:
        return {"error": f"VDISC inference error: {e}"}


# ---------------------------------------------------------------------------
# Model 2 - Reza Document: arXiv 11-class WideMLP
# ---------------------------------------------------------------------------

@st.cache_resource(max_entries=2, show_spinner=False)
def _load_arxiv_models():
    import joblib
    artifact_path = "models/Reza/arxiv_galke2022_artifact.joblib"
    pt_path = ensure_weight_file(
        "models/Reza/arxiv_galke2022_widemlp.pt", "arxiv_widemlp_pt"
    )
    if not Path(artifact_path).exists():
        return None, None
    bundle = joblib.load(artifact_path)
    pt_obj = _safe_torch_load(pt_path) if (pt_path and Path(pt_path).exists()) else None
    return bundle, pt_obj


def infer_reza_document(text: str) -> Dict[str, Any]:
    """arXiv 11-class classification (TF-IDF + WideMLP)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    bundle, pt_obj = _load_arxiv_models()
    if bundle is None:
        return {"error": "Model file not found at models/Reza/arxiv_galke2022_artifact.joblib"}

    try:
        label_names = bundle.get("label_names", bundle.get("classes", []))

        # Jalur 1: Jika bundle memuat sklearn pipeline lengkap
        pipeline = bundle.get("pipeline", bundle.get("model"))
        if pipeline is not None and hasattr(pipeline, "predict_proba"):
            proba = pipeline.predict_proba([text])[0]
        else:
            # Jalur 2 (Utama): TF-IDF dari joblib + PyTorch WideMLP dari .pt
            if pt_obj is None:
                return {
                    "error": (
                        "Bobot WideMLP (arxiv_galke2022_widemlp.pt) belum tersedia. "
                        "Pastikan file ada di models/Reza/ atau isi URL di secrets.toml [model_urls]."
                    )
                }

            vec = None
            for vk in ("tfidf_vectorizer", "vectorizer", "tfidf"):
                if vk in bundle and hasattr(bundle[vk], "transform"):
                    vec = bundle[vk]
                    break
            if vec is None:
                for v in bundle.values():
                    if hasattr(v, "transform"):
                        vec = v
                        break
            if vec is None:
                return {"error": "TF-IDF vectorizer tidak ditemukan di arxiv_galke2022_artifact.joblib."}

            xb = torch.from_numpy(vec.transform([text]).toarray().astype(np.float32))

            with torch.no_grad():
                if isinstance(pt_obj, nn.Module):
                    pt_obj.eval()
                    logits = pt_obj(xb)
                else:
                    sd = _unwrap_state_dict(pt_obj)
                    prefixes: List[str] = []
                    for k in sd:
                        p = k.rsplit(".", 1)[0]
                        if p not in prefixes:
                            prefixes.append(p)
                    lin_prefixes = [
                        p for p in prefixes if f"{p}.weight" in sd and sd[f"{p}.weight"].ndim == 2
                    ]
                    last_lin = lin_prefixes[-1]

                    x = xb
                    pending_relu = False
                    for p in prefixes:
                        wk, bk = f"{p}.weight", f"{p}.bias"
                        if wk in sd and sd[wk].ndim == 2:
                            if pending_relu:
                                x = F.relu(x)
                                pending_relu = False
                            x = F.linear(x, sd[wk], sd.get(bk))
                            if p != last_lin:
                                pending_relu = True
                        elif f"{p}.running_mean" in sd:
                            x = F.batch_norm(
                                x,
                                sd[f"{p}.running_mean"],
                                sd[f"{p}.running_var"],
                                sd.get(wk),
                                sd.get(bk),
                                training=False,
                            )
                        elif wk in sd and sd[wk].ndim == 1:
                            x = F.layer_norm(x, sd[wk].shape, sd[wk], sd.get(bk))
                    logits = x

                proba = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        pred_idx = int(np.argmax(proba))
        pred_label = label_names[pred_idx] if pred_idx < len(label_names) else str(pred_idx)
        top5_idx = np.argsort(proba)[::-1][:5]
        top5 = [
            (label_names[i] if i < len(label_names) else str(i), float(proba[i]))
            for i in top5_idx
        ]
        return {
            "label": pred_label,
            "confidence": float(proba[pred_idx]),
            "top5": top5,
        }
    except Exception as e:
        return {"error": f"arXiv WideMLP inference error: {e}"}


# ---------------------------------------------------------------------------
# Model 3 - Reza Image: WebScreenshots 4-domain ConvNeXt-Tiny
# ---------------------------------------------------------------------------

@st.cache_resource(max_entries=2, show_spinner=False)
def _load_webscreenshots_models():
    import joblib
    import torch
    import torch.nn as nn
    from torchvision.models import convnext_tiny

    artifact_path = "models/Reza/webscreenshots_convnext_tiny_artifact.joblib"
    pt_path = ensure_weight_file(
        "models/Reza/webscreenshots_convnext_tiny.pt", "webscreenshots_pt"
    )
    if not Path(artifact_path).exists():
        return None, None

    bundle = joblib.load(artifact_path)
    label_names = bundle.get(
        "label_names", bundle.get("classes", ["machinery", "music", "sport", "tourism"])
    )

    model = None
    if pt_path and Path(pt_path).exists():
        raw_obj = _safe_torch_load(pt_path)
        if isinstance(raw_obj, nn.Module):
            model = raw_obj
        else:
            sd = _unwrap_state_dict(raw_obj)
            n_classes = len(label_names) if label_names else 4
            model = convnext_tiny(weights=None)
            model.classifier[2] = nn.Linear(model.classifier[2].in_features, n_classes)
            model.load_state_dict(sd, strict=False)
        model.eval()

    return bundle, model


def infer_reza_image(image_bytes: bytes) -> Dict[str, Any]:
    """WebScreenshots 4-domain classification (ConvNeXt-Tiny)."""
    import torch
    from PIL import Image
    from torchvision import transforms

    bundle, model = _load_webscreenshots_models()
    if bundle is None:
        return {"error": "Model file not found at models/Reza/webscreenshots_convnext_tiny_artifact.joblib"}
    if model is None:
        return {
            "error": (
                "Bobot ConvNeXt-Tiny (webscreenshots_convnext_tiny.pt) belum tersedia. "
                "Pastikan file ada di models/Reza/ atau isi URL di secrets.toml [model_urls]."
            )
        }

    try:
        label_names = bundle.get(
            "label_names", bundle.get("classes", ["machinery", "music", "sport", "tourism"])
        )
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        x = transform(img).unsqueeze(0)

        with torch.no_grad():
            logits = model(x)
            proba = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        pred_idx = int(np.argmax(proba))
        pred_label = label_names[pred_idx] if pred_idx < len(label_names) else str(pred_idx)
        return {
            "label": pred_label,
            "confidence": float(proba[pred_idx]),
            "proba": {
                (label_names[i] if i < len(label_names) else str(i)): float(proba[i])
                for i in range(len(proba))
            },
        }
    except Exception as e:
        return {"error": f"WebScreenshots inference error: {e}"}


# ---------------------------------------------------------------------------
# Model 4 - Rafli Text: BugHub bug report classifier
# ---------------------------------------------------------------------------

@st.cache_resource(max_entries=2, show_spinner=False)
def _load_rafli_text_model():
    import joblib
    path = "models/Rafli/rafli_teks_bughub_model.joblib"
    if not Path(path).exists():
        return None
    return joblib.load(path)


def infer_rafli_text(text: str) -> Dict[str, Any]:
    """BugHub bug report category classification."""
    bundle = _load_rafli_text_model()
    if bundle is None:
        return {"error": "Model file not found at models/Rafli/rafli_teks_bughub_model.joblib"}
    try:
        pipeline = bundle["pipeline"]
        label_names = bundle.get("label_names", bundle.get("classes", []))
        proba = pipeline.predict_proba([text])[0]
        pred_idx = int(np.argmax(proba))
        pred_label = label_names[pred_idx] if pred_idx < len(label_names) else str(pred_idx)
        return {
            "label": pred_label,
            "confidence": float(proba[pred_idx]),
            "proba": {
                (label_names[i] if i < len(label_names) else str(i)): float(proba[i])
                for i in range(len(proba))
            },
        }
    except Exception as e:
        return {"error": str(e)}


# ---------------------------------------------------------------------------
# Model 5 - Rafli Document: Jira TAWOS resolution time regression
# ---------------------------------------------------------------------------

@st.cache_resource(max_entries=2, show_spinner=False)
def _load_rafli_doc_model():
    import joblib
    path = "models/Rafli/rafli_document_tawos_ridge_model.joblib"
    if not Path(path).exists():
        return None
    return joblib.load(path)


SLA_CLASS_DEFAULTS = ["< 1 hari", "1-3 hari", "3-7 hari", "7-14 hari", "> 14 hari"]
SLA_THRESHOLDS_DEFAULTS = [1.0, 3.0, 7.0, 14.0]


def infer_rafli_document(title: str, description: str) -> Dict[str, Any]:
    """Jira TAWOS: predict resolution time + SLA class."""
    bundle = _load_rafli_doc_model()
    if bundle is None:
        return {"error": "Model file not found at models/Rafli/rafli_document_tawos_ridge_model.joblib"}
    try:
        pipeline = bundle["pipeline"]
        text = f"{title} {description}".strip()
        log_pred = float(pipeline.predict([text])[0])
        pred_val = float(np.expm1(max(log_pred, 0.0)))

        thresholds = bundle.get("sla_thresholds", SLA_THRESHOLDS_DEFAULTS)
        labels = bundle.get("sla_labels", SLA_CLASS_DEFAULTS)

        sla_class = labels[-1]
        for i, thr in enumerate(thresholds):
            if pred_val <= thr:
                sla_class = labels[i]
                break

        return {
            "days": round(pred_val, 2),
            "sla_class": sla_class,
            "log_pred": round(log_pred, 4),
            "target_unit": bundle.get("target_unit", "resolution_time"),
        }
    except Exception as e:
        return {"error": str(e)}


# ---------------------------------------------------------------------------
# Model 6 - Rafli Image: UI Dark Pattern GBDT classifier
# ---------------------------------------------------------------------------

@st.cache_resource(max_entries=2, show_spinner=False)
def _load_rafli_image_model():
    import joblib
    path = "models/Rafli/rafli_image_dpdgpt_gbdt_model.joblib"
    if not Path(path).exists():
        return None
    try:
        return joblib.load(path)
    except Exception as e:
        st.warning(f"Gagal memuat model Rafli Image: {e}")
        return None


def infer_rafli_image(features: np.ndarray) -> Dict[str, Any]:
    """UI Dark Pattern: classify from 58-feature vector."""
    bundle = _load_rafli_image_model()
    if bundle is None:
        return {"error": "Model file not found at models/Rafli/rafli_image_dpdgpt_gbdt_model.joblib"}
    try:
        pipeline = bundle["pipeline"]
        label_names = bundle.get("label_names", bundle.get("classes", []))
        feature_cols = bundle.get("feature_columns", [])
        medians = bundle.get("feature_medians", {})

        x_arr = np.asarray(features, dtype=np.float64).reshape(1, -1)
        if feature_cols and x_arr.shape[1] == len(feature_cols):
            x_in: Any = pd.DataFrame(x_arr, columns=feature_cols)
        else:
            x_in = x_arr

        proba = pipeline.predict_proba(x_in)[0]
        pred_idx = int(np.argmax(proba))
        pred_label = label_names[pred_idx] if pred_idx < len(label_names) else str(pred_idx)
        return {
            "label": pred_label,
            "confidence": float(proba[pred_idx]),
            "proba": {
                (label_names[i] if i < len(label_names) else str(i)): float(proba[i])
                for i in range(len(proba))
            },
            "feature_columns": feature_cols,
            "feature_medians": medians,
        }
    except Exception as e:
        return {"error": str(e)}


def get_rafli_image_meta() -> Dict[str, Any]:
    """Return feature_columns and feature_medians without full inference."""
    bundle = _load_rafli_image_model()
    if bundle is None:
        return {}
    return {
        "feature_columns": bundle.get("feature_columns", []),
        "feature_medians": bundle.get("feature_medians", {}),
    }


# ---------------------------------------------------------------------------
# Model 7 - Fahmud Text: Jira Severity LSTM (Shape-Aware Weight Loader)
# ---------------------------------------------------------------------------

@st.cache_resource(max_entries=2, show_spinner=False)
def _load_fahmud_text_models():
    import torch
    import torch.nn as nn

    model_path = "models/Fahmud/Jira_LSTM_Model.pt"
    config_path = "models/Fahmud/Jira_LSTM_Config.json"
    vocab_path = "models/Fahmud/Modeling_06_1_Vocabulary.json"
    for p in (model_path, config_path, vocab_path):
        if not Path(p).exists():
            return None, None, None

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    with open(vocab_path, "r", encoding="utf-8") as f:
        raw_vocab = json.load(f)

    # Normalisasi struktur vocab:
    # - Flat dict {word: int}  â†’ pakai langsung
    # - Nested dict dengan key 'word2idx'/'vocab' â†’ ambil value-nya
    if isinstance(raw_vocab, dict):
        # Cek apakah nested (value-nya dict) atau flat (value-nya int/str)
        first_val = next(iter(raw_vocab.values()), None) if raw_vocab else None
        if isinstance(first_val, dict):
            vocab = raw_vocab.get("word2idx", raw_vocab.get("vocab", raw_vocab))
        else:
            # Sudah flat {word: index} â€” pakai langsung
            vocab = raw_vocab
    else:
        vocab = {}

    raw_obj = _safe_torch_load(model_path)

    # Jika checkpoint menyimpan nn.Module penuh
    if isinstance(raw_obj, nn.Module):
        raw_obj.eval()
        return raw_obj, vocab, config

    # Jika checkpoint menyimpan state_dict: bangun arsitektur persis sesuai shape tensor
    sd = _unwrap_state_dict(raw_obj)
    emb_key = next((k for k in sd if "emb" in k.lower() and k.endswith("weight")), None)
    lstm_ih0 = next((k for k in sd if "weight_ih_l0" in k and "_reverse" not in k), None)
    lin_weights = [
        k for k in sd if k.endswith(".weight") and sd[k].ndim == 2 and k != emb_key
    ]

    if emb_key is None or lstm_ih0 is None or not lin_weights:
        return None, vocab, config

    vocab_size, embed_dim = sd[emb_key].shape
    hidden_dim = sd[lstm_ih0].shape[0] // 4
    bidir = any("_reverse" in k for k in sd)
    layer_ids = {
        int(m.group(1))
        for k in sd
        for m in [re.search(r"weight_ih_l(\d+)", k)]
        if m
    }
    num_layers = (max(layer_ids) + 1) if layer_ids else 1
    lstm_prefix = lstm_ih0.rsplit(".", 1)[0]

    class DynamicJiraLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
            self.lstm = nn.LSTM(
                embed_dim,
                hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=bidir,
            )
            self.fc_layers = nn.ModuleList()
            for lw in lin_weights:
                out_f, in_f = sd[lw].shape
                has_b = lw[:-7] + ".bias" in sd
                self.fc_layers.append(nn.Linear(in_f, out_f, bias=has_b))

        def forward(self, x):
            x = self.embedding(x)
            out, (h_n, _) = self.lstm(x)
            first_in = self.fc_layers[0].in_features
            if bidir and first_in == hidden_dim * 2:
                feat = torch.cat((h_n[-2], h_n[-1]), dim=1)
            elif first_in == out.shape[-1]:
                feat = out[:, -1, :]
            else:
                feat = h_n[-1]

            for idx, layer in enumerate(self.fc_layers):
                feat = layer(feat)
                if idx < len(self.fc_layers) - 1:
                    feat = torch.relu(feat)
            return feat

    model = DynamicJiraLSTM()

    # Salin bobot langsung berdasarkan kecocokan parameter (anti silent mismatch!)
    with torch.no_grad():
        model.embedding.weight.copy_(sd[emb_key])
        for pname, param in model.lstm.named_parameters():
            src_key = f"{lstm_prefix}.{pname}"
            if src_key in sd and sd[src_key].shape == param.shape:
                param.copy_(sd[src_key])
        for layer, lw in zip(model.fc_layers, lin_weights):
            layer.weight.copy_(sd[lw])
            bk = lw[:-7] + ".bias"
            if layer.bias is not None and bk in sd:
                layer.bias.copy_(sd[bk])

    model.eval()
    return model, vocab, config


def infer_fahmud_text(text: str) -> Dict[str, Any]:
    """Jira Severity LSTM: 3-class severity classification."""
    import torch

    model, vocab, config = _load_fahmud_text_models()
    if model is None:
        return {"error": "Model files not found or incompatible at models/Fahmud/"}
    try:
        label_names = config.get(
            "classes", config.get("label_names", config.get("class_names", ["Critical", "Major", "Minor"]))
        )
        max_len = int(
            config.get("sequence_length", config.get("max_seq_len", config.get("seq_len", config.get("max_len", 150))))
        )
        # Vocab adalah flat {word: int_index} â€” nilai sudah int, bukan dict
        unk_idx = int(vocab.get("<OOV>", vocab.get("<UNK>", vocab.get("[UNK]", 1))))
        toks = re.findall(r"[a-z0-9]+", text.lower())[:max_len]
        tokens = [int(vocab.get(w, unk_idx)) for w in toks]
        tokens += [0] * (max_len - len(tokens))

        x = torch.tensor([tokens], dtype=torch.long)
        if hasattr(model, "embedding"):
            x = x.clamp(0, model.embedding.num_embeddings - 1)

        with torch.no_grad():
            logits = model(x)
            proba = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        pred_idx = int(np.argmax(proba))
        pred_label = label_names[pred_idx] if pred_idx < len(label_names) else str(pred_idx)
        return {
            "label": pred_label,
            "confidence": float(proba[pred_idx]),
            "proba": {
                (label_names[i] if i < len(label_names) else str(i)): float(proba[i])
                for i in range(len(proba))
            },
        }
    except Exception as e:
        return {"error": f"Jira LSTM inference error: {e}"}


# ---------------------------------------------------------------------------
# Model 8 - Fahmud Document: DocMine LDA topic modeling
# ---------------------------------------------------------------------------

@st.cache_resource(max_entries=2, show_spinner=False)
def _load_fahmud_doc_model():
    import joblib
    path = "models/Fahmud/fahmud_doc_lda_modifikasi.joblib"
    if not Path(path).exists():
        return None
    return joblib.load(path)


def infer_fahmud_document(text: str) -> Dict[str, Any]:
    """DocMine LDA: topic modeling and similar repo recommendation."""
    bundle = _load_fahmud_doc_model()
    if bundle is None:
        return {"error": "Model file not found at models/Fahmud/fahmud_doc_lda_modifikasi.joblib"}
    try:
        vectorizer = bundle["vectorizer"]
        lda_model = bundle["lda_model"]
        top_repos = bundle.get("top_repos_per_topic", {})
        topic_labels = bundle.get("topic_labels", [])
        n_topics = int(lda_model.n_components)

        x = vectorizer.transform([text.lower()])
        topic_dist = lda_model.transform(x)[0]
        dominant_topic = int(np.argmax(topic_dist))

        feature_names = vectorizer.get_feature_names_out()
        top_keywords = []
        for topic_idx, topic in enumerate(lda_model.components_):
            top_w = [str(feature_names[i]) for i in topic.argsort()[:-11:-1]]
            top_keywords.append({"topic": topic_idx, "keywords": top_w})

        recs = top_repos.get(dominant_topic, top_repos.get(str(dominant_topic), []))
        dom_label = (
            topic_labels[dominant_topic]
            if dominant_topic < len(topic_labels)
            else f"Topic {dominant_topic}"
        )

        return {
            "dominant_topic": dominant_topic,
            "dominant_topic_label": dom_label,
            "topic_distribution": topic_dist.tolist(),
            "top_keywords": top_keywords,
            "n_topics": n_topics,
            "recommendations": recs[:5],
        }
    except Exception as e:
        return {"error": str(e)}


# ---------------------------------------------------------------------------
# Model 9 - Fahmud Image: RICO Mobile UI Clustering
# ---------------------------------------------------------------------------

@st.cache_resource(max_entries=2, show_spinner=False)
def _load_fahmud_image_models():
    paths = {
        "scaler": "models/Fahmud/standard_scaler.pkl",
        "pca": "models/Fahmud/pca_95.pkl",
        "k2": "models/Fahmud/kmeans_k2.pkl",
        "k28": "models/Fahmud/kmeans_k28.pkl",
    }
    if any(not Path(p).exists() for p in paths.values()):
        return None
    return {key: _load_pkl_or_joblib(path) for key, path in paths.items()}


def infer_fahmud_image(features: np.ndarray) -> Dict[str, Any]:
    """RICO K-Means clustering (K=2 macro, K=28 granular)."""
    models = _load_fahmud_image_models()
    if models is None:
        return {"error": "Model files not found at models/Fahmud/"}
    try:
        scaler = models["scaler"]
        pca = models["pca"]
        km2 = models["k2"]
        km28 = models["k28"]

        expected_features = int(scaler.n_features_in_)
        x = np.asarray(features, dtype=np.float64).reshape(1, -1)
        if x.shape[1] != expected_features:
            return {
                "error": (
                    f"Expected {expected_features} features, got {x.shape[1]}. "
                    f"Provide a feature vector of length {expected_features}."
                )
            }

        x_scaled = scaler.transform(x)
        x_pca = pca.transform(x_scaled)

        cluster_k2 = int(km2.predict(x_pca)[0])
        cluster_k28 = int(km28.predict(x_pca)[0])
        dist_k2 = float(np.min(km2.transform(x_pca)[0]))
        dist_k28 = float(np.min(km28.transform(x_pca)[0]))

        return {
            "cluster_k2": cluster_k2,
            "cluster_k28": cluster_k28,
            "dist_k2": round(dist_k2, 4),
            "dist_k28": round(dist_k28, 4),
            "n_features_expected": expected_features,
            "n_pca_components": int(x_pca.shape[1]),
        }
    except Exception as e:
        return {"error": str(e)}


def get_fahmud_image_meta() -> Dict[str, Any]:
    """Return n_features_in and n_components without full inference."""
    models = _load_fahmud_image_models()
    if models is None:
        return {}
    return {
        "n_features_in": int(models["scaler"].n_features_in_),
        "n_pca_components": int(models["pca"].n_components_),
    }
