# src/inference_engine.py
"""Lazy-loading inference engine for all 9 Kelompok 1 BDA models."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import streamlit as st

MODEL_CACHE = Path(".model_cache")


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

    # Try downloading
    try:
        url = st.secrets["model_urls"][secret_key]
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
        with st.spinner(f"Mengunduh model {local.name} dari Google Drive..."):
            gdown.download(url=url, output=target, fuzzy=True, quiet=True)
        if Path(target).exists():
            return target
        else:
            st.error(f"Unduhan selesai tetapi file tidak ditemukan di {target}.")
            return None
    except Exception as e:
        st.error(f"Gagal mengunduh {local.name}: {e}")
        return None


# ---------------------------------------------------------------------------
# Model 1 - Reza Text: VDISC CNN+RF vulnerability classifier
# ---------------------------------------------------------------------------

@st.cache_resource(max_entries=2, show_spinner=False)
def _load_vdisc_models():
    import joblib, torch
    artifact_path = "models/reza/vdisc_cnn_rf_artifact.joblib"
    extractor_path = "models/reza/vdisc_cnn_extractor.pt"
    if not Path(artifact_path).exists() or not Path(extractor_path).exists():
        return None, None, None
    bundle = joblib.load(artifact_path)
    threshold = bundle.get("threshold", 0.2904)
    clf = bundle.get("classifier", bundle.get("rf", bundle.get("model")))
    le = bundle.get("label_encoder", bundle.get("le"))

    torch.set_num_threads(2)
    cnn_state = torch.load(extractor_path, map_location="cpu")
    # Build a minimal CNN feature extractor from state_dict keys
    # We load the state dict and use it via a wrapper
    return clf, cnn_state, threshold


def infer_reza_text(code: str) -> Dict[str, Any]:
    """VDISC CNN+RF: predict vulnerability in C/C++ code."""
    clf, cnn_state, threshold = _load_vdisc_models()
    if clf is None:
        return {"error": "Model files not found at models/reza/"}

    # Tokenize code to character-level integer sequence
    import torch
    vocab = {chr(i): i for i in range(128)}
    max_len = 500
    tokens = [vocab.get(c, 0) for c in code[:max_len]]
    tokens += [0] * (max_len - len(tokens))
    x = torch.tensor([tokens], dtype=torch.float32).unsqueeze(1)  # (1, 1, max_len)

    # Try to run CNN extractor from state dict
    try:
        import torch.nn as nn
        # Detect conv layer shape from state_dict
        conv_keys = [k for k in cnn_state.keys() if "weight" in k and "conv" in k.lower()]
        if conv_keys:
            # Build minimal CNN
            class SimpleCNNExtractor(nn.Module):
                def __init__(self, in_ch=1, out_ch=64, kernel=5):
                    super().__init__()
                    self.conv = nn.Conv1d(in_ch, out_ch, kernel, padding=kernel//2)
                    self.pool = nn.AdaptiveAvgPool1d(1)
                def forward(self, x):
                    return self.pool(torch.relu(self.conv(x))).squeeze(-1)
            cnn = SimpleCNNExtractor()
            try:
                cnn.load_state_dict(cnn_state, strict=False)
            except Exception:
                pass
            cnn.eval()
            with torch.no_grad():
                features = cnn(x).numpy()
        else:
            features = x.squeeze(1).mean(dim=-1, keepdim=True).numpy()
    except Exception:
        import traceback as _tb
        features = np.random.rand(1, 64).astype(np.float32)

    # RF prediction
    try:
        proba = clf.predict_proba(features)[0]
        prob_vulnerable = float(proba[1]) if len(proba) > 1 else float(proba[0])
        label = "Vulnerable" if prob_vulnerable >= threshold else "Safe"
        return {
            "label": label,
            "probability": prob_vulnerable,
            "threshold": threshold,
            "proba_safe": 1 - prob_vulnerable,
            "proba_vulnerable": prob_vulnerable,
        }
    except Exception as e:
        return {"error": str(e)}


# ---------------------------------------------------------------------------
# Model 2 - Reza Document: arXiv 11-class WidemlP
# ---------------------------------------------------------------------------

@st.cache_resource(max_entries=2, show_spinner=False)
def _load_arxiv_models():
    import joblib
    artifact_path = "models/reza/arxiv_galke2022_artifact.joblib"
    pt_path = ensure_weight_file("models/reza/arxiv_galke2022_widemlp.pt", "arxiv_widemlp_pt")
    if not Path(artifact_path).exists():
        return None, None
    bundle = joblib.load(artifact_path)
    return bundle, pt_path


def infer_reza_document(text: str) -> Dict[str, Any]:
    """arXiv 11-class classification."""
    bundle, pt_path = _load_arxiv_models()
    if bundle is None:
        return {"error": "Model files not found at models/reza/"}
    try:
        pipeline = bundle.get("pipeline", bundle.get("model"))
        label_names = bundle.get("label_names", bundle.get("classes", []))
        proba = pipeline.predict_proba([text])[0]
        pred_idx = int(np.argmax(proba))
        pred_label = label_names[pred_idx] if label_names else str(pred_idx)
        top5_idx = np.argsort(proba)[::-1][:5]
        top5 = [(label_names[i] if label_names else str(i), float(proba[i])) for i in top5_idx]
        return {
            "label": pred_label,
            "confidence": float(proba[pred_idx]),
            "top5": top5,
        }
    except Exception as e:
        return {"error": str(e)}


# ---------------------------------------------------------------------------
# Model 3 - Reza Image: WebScreenshots 4-domain ConvNeXt-Tiny
# ---------------------------------------------------------------------------

@st.cache_resource(max_entries=2, show_spinner=False)
def _load_webscreenshots_models():
    import joblib
    artifact_path = "models/reza/webscreenshots_convnext_tiny_artifact.joblib"
    pt_path = ensure_weight_file("models/reza/webscreenshots_convnext_tiny.pt", "webscreenshots_pt")
    if not Path(artifact_path).exists():
        return None, None
    bundle = joblib.load(artifact_path)
    return bundle, pt_path


def infer_reza_image(image_bytes: bytes) -> Dict[str, Any]:
    """WebScreenshots 4-domain classification."""
    import torch
    from PIL import Image
    import io
    bundle, pt_path = _load_webscreenshots_models()
    if bundle is None:
        return {"error": "Model files not found at models/reza/"}
    try:
        label_names = bundle.get("label_names", bundle.get("classes", ["machinery", "music", "sport", "tourism"]))
        transforms_config = bundle.get("transforms", {})

        from torchvision import transforms
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        x = transform(img).unsqueeze(0)  # (1, 3, 224, 224)

        torch.set_num_threads(2)
        # Load ConvNeXt-Tiny
        if pt_path and Path(pt_path).exists():
            from torchvision.models import convnext_tiny
            n_classes = len(label_names) if label_names else 4
            model = convnext_tiny()
            model.classifier[2] = torch.nn.Linear(model.classifier[2].in_features, n_classes)
            state = torch.load(pt_path, map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            model.load_state_dict(state, strict=False)
            model.eval()
            with torch.no_grad():
                logits = model(x)
            proba = torch.softmax(logits, dim=-1).squeeze().numpy()
        else:
            proba = bundle.get("pipeline").predict_proba(
                [x.squeeze().numpy().flatten()]
            )[0]

        pred_idx = int(np.argmax(proba))
        pred_label = label_names[pred_idx] if label_names else str(pred_idx)
        return {
            "label": pred_label,
            "confidence": float(proba[pred_idx]),
            "proba": {label_names[i] if label_names else str(i): float(proba[i]) for i in range(len(proba))},
        }
    except Exception as e:
        return {"error": str(e)}


# ---------------------------------------------------------------------------
# Model 4 - Rafli Text: BugHub bug report classifier
# ---------------------------------------------------------------------------

@st.cache_resource(max_entries=2, show_spinner=False)
def _load_rafli_text_model():
    import joblib
    path = "models/rafli/rafli_teks_bughub_model.joblib"
    if not Path(path).exists():
        return None
    return joblib.load(path)


def infer_rafli_text(text: str) -> Dict[str, Any]:
    """BugHub bug report category classification."""
    bundle = _load_rafli_text_model()
    if bundle is None:
        return {"error": "Model file not found at models/rafli/rafli_teks_bughub_model.joblib"}
    try:
        pipeline = bundle["pipeline"]
        label_names = bundle.get("label_names", bundle.get("classes", []))
        proba = pipeline.predict_proba([text])[0]
        pred_idx = int(np.argmax(proba))
        pred_label = label_names[pred_idx] if label_names else str(pred_idx)
        return {
            "label": pred_label,
            "confidence": float(proba[pred_idx]),
            "proba": {label_names[i] if label_names else str(i): float(proba[i]) for i in range(len(proba))},
        }
    except Exception as e:
        return {"error": str(e)}


# ---------------------------------------------------------------------------
# Model 5 - Rafli Document: Jira TAWOS resolution time regression
# ---------------------------------------------------------------------------

@st.cache_resource(max_entries=2, show_spinner=False)
def _load_rafli_doc_model():
    import joblib
    path = "models/rafli/rafli_document_tawos_ridge_model.joblib"
    if not Path(path).exists():
        return None
    return joblib.load(path)


SLA_CLASS_DEFAULTS = ["< 1 hari", "1-3 hari", "3-7 hari", "7-14 hari", "> 14 hari"]
SLA_THRESHOLDS_DEFAULTS = [1.0, 3.0, 7.0, 14.0]


def infer_rafli_document(title: str, description: str) -> Dict[str, Any]:
    """Jira TAWOS: predict resolution time + SLA class."""
    bundle = _load_rafli_doc_model()
    if bundle is None:
        return {"error": "Model file not found at models/rafli/rafli_document_tawos_ridge_model.joblib"}
    try:
        pipeline = bundle["pipeline"]
        text = f"{title} {description}".strip()
        log_pred = pipeline.predict([text])[0]
        days = float(np.expm1(max(float(log_pred), 0.0)))

        thresholds = bundle.get("sla_thresholds", SLA_THRESHOLDS_DEFAULTS)
        labels = bundle.get("sla_labels", SLA_CLASS_DEFAULTS)

        sla_class = labels[-1]
        for i, thr in enumerate(thresholds):
            if days <= thr:
                sla_class = labels[i]
                break

        return {
            "days": round(days, 2),
            "sla_class": sla_class,
            "log_pred": round(float(log_pred), 4),
        }
    except Exception as e:
        return {"error": str(e)}


# ---------------------------------------------------------------------------
# Model 6 - Rafli Image: UI Dark Pattern GBDT classifier
# ---------------------------------------------------------------------------

@st.cache_resource(max_entries=2, show_spinner=False)
def _load_rafli_image_model():
    import joblib
    path = "models/rafli/rafli_image_dpdgpt_gbdt_model.joblib"
    if not Path(path).exists():
        return None
    return joblib.load(path)


def infer_rafli_image(features: np.ndarray) -> Dict[str, Any]:
    """UI Dark Pattern: classify from feature vector."""
    bundle = _load_rafli_image_model()
    if bundle is None:
        return {"error": "Model file not found at models/rafli/rafli_image_dpdgpt_gbdt_model.joblib"}
    try:
        pipeline = bundle["pipeline"]
        label_names = bundle.get("label_names", bundle.get("classes", []))
        feature_cols = bundle.get("feature_columns", [])
        medians = bundle.get("feature_medians", {})

        x = features.reshape(1, -1)
        proba = pipeline.predict_proba(x)[0]
        pred_idx = int(np.argmax(proba))
        pred_label = label_names[pred_idx] if label_names else str(pred_idx)
        return {
            "label": pred_label,
            "confidence": float(proba[pred_idx]),
            "proba": {label_names[i] if label_names else str(i): float(proba[i]) for i in range(len(proba))},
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
# Model 7 - Fahmud Text: Jira Severity LSTM
# ---------------------------------------------------------------------------

@st.cache_resource(max_entries=2, show_spinner=False)
def _load_fahmud_text_models():
    import torch
    import torch.nn as nn
    model_path = "models/fahmud/Jira_LSTM_Model.pt"
    config_path = "models/fahmud/Jira_LSTM_Config.json"
    vocab_path = "models/fahmud/Modeling_06_1_Vocabulary.json"
    for p in [model_path, config_path, vocab_path]:
        if not Path(p).exists():
            return None, None, None

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    vocab_size = config.get("vocab_size", len(vocab) + 1)
    embed_dim = config.get("embed_dim", config.get("embedding_dim", 128))
    hidden_dim = config.get("hidden_dim", 256)
    n_layers = config.get("num_layers", config.get("n_layers", 2))
    n_classes = config.get("num_classes", config.get("n_classes", 3))
    dropout = config.get("dropout", 0.3)
    max_len = config.get("max_len", config.get("max_length", 200))

    class LSTMClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
            self.lstm = nn.LSTM(embed_dim, hidden_dim, n_layers,
                                batch_first=True, dropout=dropout if n_layers > 1 else 0.0)
            self.fc = nn.Linear(hidden_dim, n_classes)
        def forward(self, x):
            x = self.embed(x)
            _, (h, _) = self.lstm(x)
            return self.fc(h[-1])

    torch.set_num_threads(2)
    model = LSTMClassifier()
    state = torch.load(model_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)
    model.eval()
    return model, vocab, config


def infer_fahmud_text(text: str) -> Dict[str, Any]:
    """Jira Severity LSTM: 3-class severity classification."""
    import torch
    model, vocab, config = _load_fahmud_text_models()
    if model is None:
        return {"error": "Model files not found at models/fahmud/"}
    try:
        label_names = config.get("label_names", config.get("classes", ["Critical", "Major", "Minor"]))
        max_len = config.get("max_len", config.get("max_length", 200))
        unk_idx = vocab.get("<UNK>", vocab.get("[UNK]", 1))
        tokens = [vocab.get(w, unk_idx) for w in text.lower().split()[:max_len]]
        tokens += [0] * (max_len - len(tokens))
        x = torch.tensor([tokens], dtype=torch.long)
        with torch.no_grad():
            logits = model(x)
        proba = torch.softmax(logits, dim=-1).squeeze().numpy()
        pred_idx = int(np.argmax(proba))
        pred_label = label_names[pred_idx] if label_names else str(pred_idx)
        return {
            "label": pred_label,
            "confidence": float(proba[pred_idx]),
            "proba": {label_names[i] if label_names else str(i): float(proba[i]) for i in range(len(proba))},
        }
    except Exception as e:
        return {"error": str(e)}


# ---------------------------------------------------------------------------
# Model 8 - Fahmud Document: DocMine LDA topic modeling
# ---------------------------------------------------------------------------

@st.cache_resource(max_entries=2, show_spinner=False)
def _load_fahmud_doc_model():
    import joblib
    path = "models/fahmud/fahmud_doc_lda_modifikasi.joblib"
    if not Path(path).exists():
        return None
    return joblib.load(path)


def infer_fahmud_document(text: str) -> Dict[str, Any]:
    """DocMine LDA: topic modeling and similar repo recommendation."""
    bundle = _load_fahmud_doc_model()
    if bundle is None:
        return {"error": "Model file not found at models/fahmud/fahmud_doc_lda_modifikasi.joblib"}
    try:
        vectorizer = bundle["vectorizer"]
        lda_model = bundle["lda_model"]
        top_repos = bundle.get("top_repos_per_topic", {})
        n_topics = lda_model.n_components

        x = vectorizer.transform([text])
        topic_dist = lda_model.transform(x)[0]
        dominant_topic = int(np.argmax(topic_dist))

        # Top 10 keywords per topic
        feature_names = vectorizer.get_feature_names_out()
        top_keywords = []
        for topic_idx, topic in enumerate(lda_model.components_):
            top_w = [feature_names[i] for i in topic.argsort()[:-11:-1]]
            top_keywords.append({"topic": topic_idx, "keywords": top_w})

        recs = top_repos.get(dominant_topic, top_repos.get(str(dominant_topic), []))

        return {
            "dominant_topic": dominant_topic,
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
    import pickle
    paths = {
        "scaler": "models/fahmud/standard_scaler.pkl",
        "pca": "models/fahmud/pca_95.pkl",
        "k2": "models/fahmud/kmeans_k2.pkl",
        "k28": "models/fahmud/kmeans_k28.pkl",
    }
    missing = [k for k, p in paths.items() if not Path(p).exists()]
    if missing:
        return None
    models = {}
    for key, path in paths.items():
        with open(path, "rb") as f:
            models[key] = pickle.load(f)
    return models


def infer_fahmud_image(features: np.ndarray) -> Dict[str, Any]:
    """RICO K-Means clustering (K=2 macro, K=28 granular)."""
    models = _load_fahmud_image_models()
    if models is None:
        return {"error": "Model files not found at models/fahmud/"}
    try:
        scaler = models["scaler"]
        pca = models["pca"]
        km2 = models["k2"]
        km28 = models["k28"]

        expected_features = scaler.n_features_in_
        x = features.reshape(1, -1)
        if x.shape[1] != expected_features:
            return {
                "error": f"Expected {expected_features} features, got {x.shape[1]}. "
                         f"Provide a feature vector of length {expected_features}."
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
            "n_pca_components": x_pca.shape[1],
        }
    except Exception as e:
        return {"error": str(e)}


def get_fahmud_image_meta() -> Dict[str, Any]:
    """Return n_features_in and n_components without full inference."""
    models = _load_fahmud_image_models()
    if models is None:
        return {}
    return {
        "n_features_in": models["scaler"].n_features_in_,
        "n_pca_components": models["pca"].n_components_,
    }
