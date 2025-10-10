# -*- coding: utf-8 -*-
# Streamlit GUI for: Seepage Discharge through Earthen Dam – Smart Predictor
# Title (per user): Metaheuristic Driven CatBoost for Accurate Seepage Prediction in Heterogeneous Earth-Fill Dams on Permeable Foundations
#
# Layout:
#   Left  = Inputs + big prediction readout
#   Right = Reference sketch (auto-fit, with upload fallback)
#   Bottom = Predict, Clear, Recall, Save Inputs (JSON), Load Inputs (JSON)
# Tabs:
#   Predict, Batch, History
#
# Notes:
#   • Deterministic CPU predictions; cached model; 7 features X1..X7
#   • Scientific-notation parser (e.g., 1e-3, 1.2×10^-3, 1.2*10^-3, etc.)
#   • No authors or paper citations (as requested)

import os
import json
from io import BytesIO
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import joblib
import matplotlib.pyplot as plt  # (not used, but kept for easy future plots)
import requests  # for optional GitHub fallback download

# ==============================
# Page / Theme Config
# ==============================
APP_TITLE = (
    "Metaheuristic Driven CatBoost for Accurate Seepage Prediction in Heterogeneous\n"
    "Earth-Fill Dams on Permeable Foundations"
)

st.set_page_config(page_title="Seepage Prediction – CatBoost", page_icon="💧", layout="wide")

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&family=Source+Serif+4:wght@700&display=swap');

      :root {
        --ui-bg: #ffffff;          /* background */
        --ui-card: #ffffff;        /* cards */
        --ui-border: #d7d7d7;      /* borders */
        --ui-text: #111111;        /* main text */
        --ui-text-muted: #666666;  /* muted text */
        --ui-accent: #000000;      /* accent (black) */
      }

      .stApp { background: var(--ui-bg); color: var(--ui-text); }
      .block-container { padding-top: .75rem; padding-bottom: 2rem; }
      body, .stApp, p, div, span, label, input, select, textarea {
        font-family: "Inter", system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
        color: var(--ui-text);
        font-size: 16px;
      }
      h1, h2, h3, h4, h5, h6 {
        font-family: "Source Serif 4", Georgia, "Times New Roman", serif;
        color: var(--ui-text);
        font-weight: 700;
      }
      .card {
        padding: 1rem 1.25rem;
        border-radius: 12px;
        border: 1px solid var(--ui-border);
        background: var(--ui-card);
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.06);
      }
      .big-number {
        font-size: 44px;
        font-weight: 800;
        color: var(--ui-accent);
        margin: .2rem 0 .6rem;
      }
      input, textarea, select {
        background: var(--ui-card) !important;
        color: var(--ui-text) !important;
        border: 1px solid var(--ui-border) !important;
        border-radius: 10px !important;
      }
      .stNumberInput input {
        background: var(--ui-card) !important;
        color: var(--ui-text) !important;
        border: 1px solid var(--ui-border) !important;
        border-radius: 10px !important;
      }
      .stSelectbox div[role="combobox"] {
        background: var(--ui-card);
        border: 1px solid var(--ui-border);
        border-radius: 10px;
        color: var(--ui-text);
      }
      .stButton > button[kind="primary"] {
        background: #ffffff !important;
        color: #000000 !important;
        border: 1px solid var(--ui-border) !important;
        border-radius: 10px;
        padding: .6rem 1rem;
        font-weight: 800;
      }
      .stButton > button[kind="secondary"] {
        background: #f4f4f4 !important;
        color: var(--ui-text) !important;
        border: 1px solid var(--ui-border);
        border-radius: 10px;
        padding: .55rem 1rem;
        font-weight: 700;
      }
      .stTabs [data-baseweb="tab-list"] { gap: 8px; }
      .stTabs [data-baseweb="tab"] {
        background: #ffffff;
        color: var(--ui-text);
        border: 1px solid var(--ui-border);
        border-radius: 10px;
        padding: .45rem 1rem;
        font-weight: 700;
      }
      .stTabs [aria-selected="true"] {
        background: #ffffff !important;
        color: var(--ui-accent) !important;
        border-color: var(--ui-accent) !important;
      }
      .muted { color: var(--ui-text-muted); font-size: 0.95rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================
# Config / Constants (7 features)
# ==============================
FEATURE_KEYS = ['X1','X2','X3','X4','X5','X6','X7']
LABELS = {
    'X1': "B (crest width, m)",
    'X2': "D (foundation depth, m)",
    'X3': "Hcotα (upstream horiz. distance, m)",
    'X4': "Hcotθ (downstream horiz. distance, m)",
    'X5': "h (reservoir water depth, m)",
    'X6': "K' (core/shell permeability ratio, –)",
    'X7': "K_f (foundation permeability, m/s)",
}
TOOLTIPS = {
    'X1': "Crest width of the dam (m).",
    'X2': "Depth of the pervious foundation (m).",
    'X3': "Horizontal distance at the upstream slope (m).",
    'X4': "Horizontal distance at the downstream slope (m).",
    'X5': "Water depth in the reservoir (m).",
    'X6': "Permeability ratio of core to shell (dimensionless).",
    'X7': "Permeability of foundation material (m/s).",
}
# Provide generous numeric ranges and defaults (adjust to your dataset as needed)
FEATURE_RANGES = {
    'X1': (0.1, 50.0, 1.027),
    'X2': (0.1, 50.0, 1.0),
    'X3': (0.0, 200.0, 0.0006),
    'X4': (0.0, 200.0, 0.0121),
    'X5': (0.0, 100.0, 1.0),
    'X6': (0.0, 10.0, 0.313),
    'X7': (1e-8, 1.0, 0.313),
}
SLIDER_SPEC = {
    'X1': dict(step=1e-3, fmt="%.3f"),
    'X2': dict(step=1e-3, fmt="%.3f"),
    'X3': dict(step=1e-6, fmt="%.6f"),
    'X4': dict(step=1e-6, fmt="%.6f"),
    'X5': dict(step=1e-3, fmt="%.3f"),
    'X6': dict(step=1e-3, fmt="%.3f"),
    'X7': dict(step=1e-6, fmt="%.6f"),
}
PRESETS = {
    "— choose a preset —": None,
    "Baseline": [1.027, 1.0, 0.0006, 0.0121, 1.0, 0.313, 0.313],
}

IMAGE_CANDIDATES = [
    Path("assets/sketch.png"),
    Path("sketch.png"),
]

# ==============================
# Helpers
# ==============================

def parse_number(s: str) -> float:
    """Parse normal floats and scientific notation including forms like:
    1e-3, 1E-3, 1.2×10^-3, 1.2x10^-3, 1.2 * 10^-3, 1.2·10^-3
    """
    if s is None:
        raise ValueError("Empty")
    txt = str(s).strip().replace(" ", "")
    if txt == "":
        raise ValueError("Empty")
    try:
        return float(txt)
    except Exception:
        pass
    txt_norm = (
        txt.replace("×", "x").replace("*", "x").replace("·", "x").replace("X", "x")
    )
    import re
    m = re.fullmatch(r'([+-]?\d*\.?\d+)x10\^?([+-]?\d+)', txt_norm)
    if m:
        a = float(m.group(1)); b = int(m.group(2)); return a * (10 ** b)
    if "x10" in txt_norm:
        a_str, b_str = txt_norm.split("x10", 1)
        if b_str.startswith("^"):
            b_str = b_str[1:]
        a = float(a_str); b = int(b_str); return a * (10 ** b)
    raise ValueError(f"Invalid number: {s}")


def _lock_model_deterministic(model):
    """Force single-thread CPU prediction & return expected feature names if available."""
    expected = None
    try:
        model.get_booster().set_param({"predictor": "cpu_predictor", "nthread": 1})
    except Exception:
        pass
    try:
        model.set_params(n_jobs=1, nthread=1, thread_count=1)
    except Exception:
        pass
    for attr in ("feature_names_in_", "feature_names_", "feature_names"):
        if hasattr(model, attr):
            try:
                names = getattr(model, attr)
                expected = list(map(str, names))
                break
            except Exception:
                expected = None
    return expected


def _ordered_df(values: dict, expected_names):
    """Build 1-row DataFrame with correct column order."""
    cols = list(map(str, expected_names)) if expected_names else FEATURE_KEYS[:]
    row = [values[c] for c in cols]
    return pd.DataFrame([row], columns=cols).astype(np.float32)


def json_download_bytes(obj) -> BytesIO:
    buf = BytesIO(); buf.write(json.dumps(obj, indent=2).encode("utf-8")); buf.seek(0); return buf


def clip_to_bounds(vals: list[float]) -> list[float]:
    out = []
    for v, k in zip(vals, FEATURE_KEYS):
        lo, hi, _ = FEATURE_RANGES[k]
        out.append(min(max(float(v), lo), hi))
    return out


def find_local_image() -> Image.Image | None:
    for p in IMAGE_CANDIDATES:
        if Path(p).exists():
            try:
                return Image.open(p)
            except Exception:
                pass
    return None

# ==============================
# Model management (upload or path)
# ==============================
MODEL_URL = "https://raw.githubusercontent.com/mkamel24/dam/main/models/CatBoost.joblib"
MODEL_DEFAULT_PATH = Path("models/CatBoost.joblib")


def ensure_model_file(path: Path, url: str) -> Path:
    """Ensure a local model file exists; if missing, try to download from GitHub raw."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        return path
    # Try GitHub fallback
    try:
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        path.write_bytes(r.content)
        return path
    except Exception as e:
        raise FileNotFoundError(f"Model not found at {path} and could not download from {url}: {e}")


@st.cache_resource(show_spinner=False)
def load_model(uploaded_bytes: bytes | None, local_path: str | None):
    """Load a model from uploaded file, local path, or GitHub fallback.
    Tries joblib first; on failure, falls back to CatBoost .cbm loader.
    Returns (model, expected_feature_names|None).
    """
    def _joblib_or_catboost_from_path(p: Path):
        # Try joblib first
        try:
            m = joblib.load(p)
            expected = _lock_model_deterministic(m)
            return m, expected
        except Exception as e_joblib:
            # Try CatBoost native format
            try:
                from catboost import CatBoostRegressor
                m = CatBoostRegressor()
                m.load_model(str(p))  # .cbm or JSON
                expected = _lock_model_deterministic(m)
                return m, expected
            except Exception as e_cbm:
                raise FileNotFoundError(
                    f"Could not load model from {p}. joblib error: {e_joblib!r}; CatBoost load_model error: {e_cbm!r}"
                )

    # 1) Uploaded file wins
    if uploaded_bytes:
        tmp = MODEL_DEFAULT_PATH  # reuse default path location
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(uploaded_bytes)
        return _joblib_or_catboost_from_path(tmp)

    # 2) Local path or default repo path
    path = Path(local_path) if local_path else MODEL_DEFAULT_PATH
    if not path.exists() or path.stat().st_size == 0:
        # 3) Fallback: try to fetch from GitHub
        try:
            path = ensure_model_file(MODEL_DEFAULT_PATH, MODEL_URL)
        except Exception as e:
            raise FileNotFoundError(f"Model path not found ({path}) and download failed: {e}")

    # Safety: guard against accidentally-downloaded HTML
    try:
        head = path.read_bytes()[:64]
        if head.startswith(b"<!DOCTYPE") or head.startswith(b"<html"):
            raise FileNotFoundError(
                f"Downloaded file at {path} appears to be HTML, not a model. Check MODEL_URL."
            )
    except Exception:
        pass

    return _joblib_or_catboost_from_path(path)

    # 2) Local path or default repo path
    path = Path(local_path) if local_path else MODEL_DEFAULT_PATH
    if not path.exists():
        # 3) Fallback: try to fetch from GitHub
        path = ensure_model_file(MODEL_DEFAULT_PATH, MODEL_URL)

    m = joblib.load(path)
    expected = _lock_model_deterministic(m)
    return m, expected


def predict_one(values_dict, model, expected):
    try:
        model.get_booster().set_param({"predictor": "cpu_predictor", "nthread": 1})
    except Exception:
        pass
    try:
        model.set_params(n_jobs=1, nthread=1, thread_count=1)
    except Exception:
        pass
    X = _ordered_df(values_dict, expected)
    y = model.predict(X)
    return float(np.ravel(y)[0])

# ==============================
# Session state
# ==============================
if "last_inputs" not in st.session_state:
    st.session_state.last_inputs = None
if "history" not in st.session_state:
    st.session_state.history = []
if "current_pred" not in st.session_state:
    st.session_state.current_pred = None
if "current_inputs" not in st.session_state:
    st.session_state.current_inputs = {k: FEATURE_RANGES[k][2] for k in FEATURE_KEYS}
if "sketch_bytes" not in st.session_state:
    st.session_state.sketch_bytes = None
if "model_bytes" not in st.session_state:
    st.session_state.model_bytes = None

# ==============================
# Header
# ==============================
st.title(APP_TITLE)
st.caption("Interactive CatBoost-based seepage discharge predictor (q, m³/s/m). Upload your model or point to a local path.")

# Tabs
tab_predict, tab_batch, tab_hist = st.tabs(["Predict", "Batch", "History"]) 

# ==============================
# PREDICT TAB
# ==============================
with tab_predict:
    col_left, col_right = st.columns([3, 2], gap="large")

    with col_left:
        st.markdown("#### Model Source")
        c1, c2 = st.columns([1, 1])
        with c1:
            up_model = st.file_uploader("Upload .joblib model", type=["joblib"], key="upl_model")
            if up_model is not None:
                st.session_state.model_bytes = up_model.read()
        with c2:
            model_path_str = st.text_input("Or local model path (optional)", value="models/CatBoost.joblib")

        # Try to load model lazily only when predicting

        st.markdown("#### Prediction")
        big = "—" if st.session_state.current_pred is None else f"{st.session_state.current_pred:.6f}"
        st.markdown(
            f"<div class='card'><div class='big-number'>{big}</div>"
            f"<div>Seepage discharge q (m³/s/m)</div></div>",
            unsafe_allow_html=True,
        )

        st.markdown("#### Input Parameters")

        # Preset
        preset = st.selectbox("Preset", list(PRESETS.keys()), index=0)
        if PRESETS.get(preset):
            vals = clip_to_bounds(PRESETS[preset])
            st.session_state.current_inputs = {k: float(v) for k, v in zip(FEATURE_KEYS, vals)}

        # Numeric inputs (3–4 per row)
        ordered_keys = FEATURE_KEYS[:]
        help_texts = TOOLTIPS
        for i in range(0, len(ordered_keys), 4):
            cols = st.columns(4)
            for j, k in enumerate(ordered_keys[i:i+4]):
                lo, hi, df = FEATURE_RANGES[k]
                spec = SLIDER_SPEC[k]
                default_val = float(st.session_state.current_inputs.get(k, df))
                default_val = float(min(max(default_val, float(lo)), float(hi)))
                with cols[j]:
                    st.session_state.current_inputs[k] = st.number_input(
                        LABELS[k],
                        min_value=float(lo),
                        max_value=float(hi),
                        value=default_val,
                        step=float(spec["step"]),
                        format=spec["fmt"],
                        help=help_texts.get(k, ""),
                    )

        # Bottom row buttons
        c1, c2, c3, c4, c5 = st.columns([1,1,1,1,1])
        with c1:
            if st.button("Predict", use_container_width=True, type="primary"):
                try:
                    values = {k: float(st.session_state.current_inputs[k]) for k in FEATURE_KEYS}
                    model, expected = load_model(
                        st.session_state.model_bytes, model_path_str if model_path_str else None
                    )
                    y = predict_one(values, model, expected)
                    st.session_state.current_pred = y
                    st.session_state.last_inputs = [values[k] for k in FEATURE_KEYS]
                    rec = {"Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), **values, "q (m³/s/m)": round(float(y), 6)}
                    st.session_state.history.append(rec)
                    st.success("Prediction complete.")
                except FileNotFoundError as e:
                    st.error(str(e))
                except Exception as e:
                    st.error(f"Prediction error: {e}")
        with c2:
            if st.button("Clear", use_container_width=True):
                st.session_state.current_pred = None
                st.session_state.current_inputs = {k: FEATURE_RANGES[k][2] for k in FEATURE_KEYS}
                st.info("Cleared.")
        with c3:
            disabled = st.session_state.last_inputs is None
            if st.button("Recall Last", use_container_width=True, disabled=disabled):
                if st.session_state.last_inputs is not None:
                    for k, v in zip(FEATURE_KEYS, st.session_state.last_inputs):
                        st.session_state.current_inputs[k] = float(v)
                    st.success("Recalled last inputs.")
        with c4:
            buf = json_download_bytes(st.session_state.current_inputs)
            st.download_button("Save Inputs (JSON)", data=buf, file_name="inputs.json",
                               mime="application/json", use_container_width=True)
        with c5:
            up = st.file_uploader("Load Inputs", type=["json"], label_visibility="collapsed", key="upl_json_predict")
            if up is not None:
                try:
                    data = json.loads(up.read().decode("utf-8"))
                    for k in FEATURE_KEYS:
                        if k in data:
                            # allow sci-notation-like strings in JSON
                            st.session_state.current_inputs[k] = float(parse_number(data[k]))
                    st.success("Inputs loaded.")
                except Exception as e:
                    st.error(f"Invalid JSON: {e}")

    # RIGHT: reference sketch (upload fallback)
    with col_right:
        st.markdown("#### Reference Sketch")
        up = st.file_uploader("Upload sketch (PNG/JPG)", type=["png", "jpg", "jpeg"], label_visibility="collapsed", key="upl_img")
        if up is not None:
            st.session_state.sketch_bytes = up.read()

        img = None
        if st.session_state.sketch_bytes is not None:
            try:
                img = Image.open(BytesIO(st.session_state.sketch_bytes))
            except Exception:
                st.warning("Uploaded file isn't a valid image. Falling back to local file…")

        if img is None:
            img = find_local_image()

        if img is None:
            st.info("No image found. Add one at `assets/sketch.png` in the repo or upload above.")
        else:
            st.image(img, use_container_width=True)

# ==============================
# BATCH TAB
# ==============================
with tab_batch:
    st.markdown("### Batch Predictions (CSV → CSV)")
    st.write("Upload a CSV with columns **X1..X7** (any order). The app will align them to the model's expected names.")

    c1, c2 = st.columns([1,1])
    with c1:
        up_model_b = st.file_uploader("Upload .joblib model (if not provided in Predict tab)", type=["joblib"], key="upl_model_batch")
    with c2:
        model_path_b = st.text_input("Or local model path (optional)", value="", key="model_path_b")

    up_csv = st.file_uploader("Upload CSV", type=["csv"], key="upl_csv")
    if up_csv is not None:
        try:
            df = pd.read_csv(up_csv, dtype=str)  # read as strings to allow sci-notation variants
            # Parse & coerce
            for c in FEATURE_KEYS:
                if c not in df.columns:
                    st.error(f"CSV missing column: {c}"); st.stop()
                df[c] = df[c].astype(str).map(lambda s: float(parse_number(s)))

            # Load model (prefer batch tab upload, then predict tab state, then path)
            model_bytes = up_model_b.read() if up_model_b is not None else st.session_state.model_bytes
            m, expected = load_model(model_bytes, model_path_b if model_path_b else None)

            # Align to expected order
            ordered_cols = expected if expected else FEATURE_KEYS
            X = df[[str(c) for c in ordered_cols]].astype(np.float32)

            # Deterministic inference
            try:
                m.get_booster().set_param({"predictor":"cpu_predictor","nthread":1})
            except Exception:
                pass
            try:
                m.set_params(n_jobs=1, nthread=1, thread_count=1)
            except Exception:
                pass

            preds = np.array(m.predict(X)).ravel().astype(float)
            out = df.copy()
            out["q_numeric_m3_s_per_m"] = preds
            out["q_formatted"] = [f"{v:.6f}" if abs(v) >= 1e-3 else f"{v:.3e}" for v in preds]

            st.success("Batch predictions complete.")
            st.dataframe(out.head(20), use_container_width=True)
            csv_bytes = out.to_csv(index=False).encode("utf-8")
            st.download_button("Download predictions CSV", data=csv_bytes,
                               file_name="predictions.csv", mime="text/csv")
        except FileNotFoundError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Batch error: {e}")

# ==============================
# HISTORY TAB
# ==============================
with tab_hist:
    st.markdown("### Session History")
    if len(st.session_state.history) == 0:
        st.info("No history yet. Make a prediction in the Predict tab.")
    else:
        hist_df = pd.DataFrame(st.session_state.history)
        st.dataframe(hist_df, use_container_width=True)
        csv_bytes = hist_df.to_csv(index=False).encode("utf-8")
        st.download_button("Download History CSV", data=csv_bytes,
                           file_name="history.csv", mime="text/csv")
        if st.button("Clear History"):
            st.session_state.history = []
            st.rerun()
