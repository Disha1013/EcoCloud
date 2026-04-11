"""
EcoCloud — Streamlit Frontend
Wires directly into the EcoCloud backend (utils/code_analyzer.py, utils/code_optimizer.py).
All UI tokens preserved from the original design; data transfer rewritten for our API.
"""

from __future__ import annotations

import os
import sys

ROOT = os.path.abspath(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import streamlit as st

# ── Backend imports ───────────────────────────────────────────────────────────
from utils.code_analyzer import CodeAnalyzer
from utils.code_optimizer import optimize_with_gemini
from utils.feature_extractor import FeatureExtractor
from models.ml_models import CarbonFootprintMLModel
from config.settings import config
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(page_title="EcoCloud", page_icon="🌱", layout="wide")

# ─────────────────────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────────────────────

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None
if "optimized_code" not in st.session_state:
    st.session_state.optimized_code = None
if "source_code" not in st.session_state:
    st.session_state.source_code = ""

# ─────────────────────────────────────────────────────────────────────────────
# Cached backend initialisation
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def get_analyzer(region_key: str) -> CodeAnalyzer:
    """Load (or train-on-the-fly if needed) the ML model once per region."""
    analyzer = CodeAnalyzer(model_type="ml", region=region_key)
    model_path = Path(config.MODEL_PATHS["carbon_footprint"])
    if model_path.exists():
        try:
            analyzer.ml_model.load(model_path)
        except Exception:
            analyzer.model_type = "heuristic"
    else:
        analyzer.model_type = "heuristic"
    return analyzer

# ─────────────────────────────────────────────────────────────────────────────
# CSS — pixel-perfect preservation of original tokens
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=Manrope:wght@400;600;700;800&display=swap');

    :root {
      --bg: #081120;
      --bg-soft: #0e1b31;
      --panel: rgba(9, 17, 32, 0.78);
      --panel-strong: rgba(14, 27, 49, 0.92);
      --surface: #f6f8ff;
      --surface-2: #eaf0ff;
      --text: #ecf2ff;
      --muted: #a9bbde;
      --ink: #16253d;
      --line: rgba(146, 172, 230, 0.20);
      --accent: #69e2b1;
      --accent-2: #7ea7ff;
      --accent-3: #3f66ff;
      --shadow: 0 24px 80px rgba(0, 0, 0, 0.32);
      --radius: 24px;
    }

    html, body, [class*="css"] {
      font-family: 'Manrope', sans-serif;
    }

    .stApp,
    div[data-testid="stAppViewContainer"],
    div[data-testid="stMain"],
    section[data-testid="stSidebar"] {
      background:
        radial-gradient(circle at top left, rgba(85, 119, 255, 0.24), transparent 28%),
        radial-gradient(circle at top right, rgba(105, 226, 177, 0.18), transparent 22%),
        linear-gradient(180deg, #07101e 0%, #0a1630 52%, #081120 100%) !important;
      color: var(--text) !important;
    }

    div[data-testid="stHeader"] {
      background: transparent !important;
      height: 0;
    }

    .main .block-container {
      max-width: 1260px;
      padding-top: 24px;
      padding-bottom: 48px;
    }

    .stMarkdown, .stMarkdown p, .stMarkdown span, .stMarkdown li,
    .stText, .stCaption, .stDataFrame, label {
      color: var(--text) !important;
    }

    .stSelectbox label,
    .stTextArea label,
    .stFileUploader label {
      color: var(--muted) !important;
      font-size: 14px !important;
      font-weight: 700 !important;
      letter-spacing: 0.03em;
      text-transform: uppercase;
    }

    .stSelectbox div[data-baseweb="select"] > div,
    .stTextArea textarea,
    .stTextInput input,
    .stNumberInput input {
      background: rgba(255, 255, 255, 0.98) !important;
      color: var(--ink) !important;
      border: 1px solid rgba(126, 167, 255, 0.35) !important;
      border-radius: 16px !important;
      box-shadow: none !important;
    }

    .stTextArea textarea {
      min-height: 320px;
      font-size: 18px !important;
      line-height: 1.6;
    }

    .stFileUploader {
      background: rgba(255, 255, 255, 0.06);
      border: 1px dashed rgba(126, 167, 255, 0.35);
      border-radius: 18px;
      padding: 10px;
    }

    .stFileUploader * {
      color: var(--text) !important;
    }

    .stButton > button,
    .stDownloadButton > button {
      height: 52px;
      border-radius: 16px;
      border: 0 !important;
      background: linear-gradient(135deg, var(--accent) 0%, var(--accent-2) 100%) !important;
      color: #081120 !important;
      font-weight: 800 !important;
      font-size: 16px !important;
      box-shadow: 0 14px 30px rgba(90, 151, 255, 0.22);
    }

    .stDownloadButton > button {
      width: 100%;
    }

    /* ── Expander dark styling ── */
    .streamlit-expanderHeader {
      background: rgba(255,255,255,0.04) !important;
      border: 1px solid var(--line) !important;
      border-radius: 14px !important;
      color: var(--text) !important;
      font-weight: 700 !important;
    }
    .streamlit-expanderContent {
      background: rgba(9, 17, 32, 0.60) !important;
      border: 1px solid var(--line) !important;
      border-top: 0 !important;
      border-radius: 0 0 14px 14px !important;
    }

    /* ── Dataframe ── */
    .stDataFrame { border-radius: 14px !important; overflow: hidden; }

    .ec-shell { display: grid; gap: 28px; }

    .ec-nav {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 14px 4px 8px 4px;
    }

    .ec-brand-wrap { display: flex; align-items: center; gap: 12px; }

    .ec-brand-badge {
      position: relative;
      width: 56px; height: 56px;
      border-radius: 18px;
      background: linear-gradient(145deg, rgba(105, 226, 177, 0.18), rgba(63, 102, 255, 0.28));
      border: 1px solid rgba(255, 255, 255, 0.14);
      box-shadow: inset 0 1px 0 rgba(255,255,255,0.12), 0 10px 24px rgba(0,0,0,0.24);
      overflow: hidden;
    }
    .ec-brand-badge::before {
      content: "";
      position: absolute; inset: 13px;
      border-radius: 16px 16px 16px 4px;
      border: 3px solid rgba(236, 242, 255, 0.92);
      transform: rotate(45deg);
    }
    .ec-brand-badge::after {
      content: "";
      position: absolute;
      width: 14px; height: 14px; right: 10px; top: 10px;
      border-radius: 999px;
      background: linear-gradient(135deg, var(--accent), #d7fff0);
      box-shadow: 0 0 16px rgba(105, 226, 177, 0.55);
    }

    .ec-brand {
      font-family: 'Space Grotesk', sans-serif;
      color: var(--text); font-size: 40px; font-weight: 700;
      line-height: 1; letter-spacing: -0.05em;
    }
    .ec-nav-copy { color: var(--muted); font-size: 14px; font-weight: 600; }

    .ec-hero { display: grid; grid-template-columns: 1.4fr 0.9fr; gap: 20px; align-items: stretch; }

    .ec-hero-card, .ec-panel, .ec-doc-card, .ec-about {
      background: var(--panel);
      backdrop-filter: blur(12px);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
    }

    .ec-hero-card {
      padding: 36px;
      position: relative; overflow: hidden;
    }
    .ec-hero-card::before {
      content: ""; position: absolute; inset: 0;
      background: linear-gradient(135deg, rgba(126,167,255,0.12), transparent 40%, rgba(105,226,177,0.08));
      pointer-events: none;
    }

    .ec-kicker {
      display: inline-flex; gap: 8px; align-items: center;
      padding: 8px 12px; border-radius: 999px;
      background: rgba(126, 167, 255, 0.12);
      color: #dbe7ff; font-size: 13px; font-weight: 700;
      letter-spacing: 0.04em; text-transform: uppercase;
    }

    .ec-hero-title {
      margin: 18px 0 14px 0;
      font-family: 'Space Grotesk', sans-serif;
      font-size: 64px; line-height: 0.95; letter-spacing: -0.05em; color: var(--text);
    }

    .ec-hero-sub {
      margin: 0; max-width: 760px;
      color: var(--muted); font-size: 20px; line-height: 1.65;
    }

    .ec-hero-meta { display: flex; gap: 12px; margin-top: 26px; flex-wrap: wrap; }

    .ec-tag {
      padding: 10px 14px; border-radius: 999px;
      border: 1px solid var(--line);
      color: #dce7ff; font-size: 14px; font-weight: 700;
      background: rgba(255, 255, 255, 0.04);
    }

    .ec-stats { display: grid; gap: 14px; }

    .ec-stat {
      padding: 24px; border-radius: 22px;
      background: var(--panel-strong); border: 1px solid var(--line);
    }
    .ec-stat-label {
      color: var(--muted); font-size: 13px;
      text-transform: uppercase; letter-spacing: 0.06em; font-weight: 700;
    }
    .ec-stat-value {
      margin-top: 10px; color: var(--text);
      font-family: 'Space Grotesk', sans-serif;
      font-size: 38px; font-weight: 700; letter-spacing: -0.04em;
    }

    .ec-grid { display: grid; grid-template-columns: 1.05fr 0.95fr; gap: 20px; align-items: start; }

    .ec-panel { padding: 28px; }

    .ec-panel-title {
      font-family: 'Space Grotesk', sans-serif;
      color: var(--text); font-size: 30px; font-weight: 700;
      letter-spacing: -0.03em; margin: 0 0 8px 0;
    }
    .ec-panel-sub {
      color: var(--muted); margin: 0 0 22px 0;
      font-size: 16px; line-height: 1.6;
    }

    .ec-result-empty {
      min-height: 320px; border-radius: 22px;
      border: 1px dashed rgba(126, 167, 255, 0.30);
      display: grid; place-items: center;
      text-align: center;
      background: rgba(255, 255, 255, 0.03);
      color: var(--muted); padding: 24px;
    }
    .ec-empty-mark {
      font-family: 'Space Grotesk', sans-serif;
      font-size: 72px; line-height: 1; color: #7ea7ff; margin-bottom: 12px;
    }

    /* 4-up metric grid */
    .ec-metrics {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px; margin-bottom: 18px;
    }
    .ec-metric {
      background: var(--surface); border-radius: 18px;
      padding: 18px; border: 1px solid rgba(126, 167, 255, 0.24);
    }
    .ec-metric-value {
      color: var(--ink);
      font-family: 'Space Grotesk', sans-serif;
      font-size: 26px; font-weight: 700; letter-spacing: -0.03em;
    }
    .ec-metric-label {
      color: #5b6f95; font-size: 13px; font-weight: 700;
      text-transform: uppercase; letter-spacing: 0.05em; margin-top: 6px;
    }

    /* severity badge */
    .ec-severity {
      display: inline-flex; align-items: center; gap: 8px;
      padding: 8px 16px; border-radius: 999px;
      font-size: 14px; font-weight: 800; letter-spacing: 0.04em;
      text-transform: uppercase; margin-bottom: 16px;
    }
    .sev-excellent { background: rgba(105,226,177,0.18); color: #69e2b1; border: 1px solid rgba(105,226,177,0.35); }
    .sev-good      { background: rgba(126,167,255,0.18); color: #7ea7ff; border: 1px solid rgba(126,167,255,0.35); }
    .sev-acceptable{ background: rgba(255,206,84,0.18);  color: #f5c842; border: 1px solid rgba(255,206,84,0.35); }
    .sev-poor      { background: rgba(255,140,80,0.18);  color: #ff8c50; border: 1px solid rgba(255,140,80,0.35); }
    .sev-critical  { background: rgba(255,80,80,0.18);   color: #ff5050; border: 1px solid rgba(255,80,80,0.35); }

    /* detected-patterns row */
    .ec-patterns { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
    .ec-pattern-pill {
      padding: 6px 12px; border-radius: 999px;
      background: rgba(255,255,255,0.06); border: 1px solid var(--line);
      color: #c4d4f7; font-size: 12px; font-weight: 700;
      text-transform: uppercase; letter-spacing: 0.04em;
    }
    .ec-pattern-pill.high { border-color: rgba(255,80,80,0.4); color: #ff9090; background: rgba(255,80,80,0.08); }

    /* suggestion card */
    .ec-suggestion {
      background: rgba(255,255,255,0.04);
      border: 1px solid var(--line); border-radius: 16px;
      padding: 16px 18px; margin-bottom: 10px;
    }
    .ec-suggestion-head {
      display: flex; justify-content: space-between; align-items: center;
      margin-bottom: 6px;
    }
    .ec-suggestion-name { color: var(--text); font-weight: 700; font-size: 15px; }
    .ec-suggestion-badge {
      padding: 4px 10px; border-radius: 999px;
      background: rgba(105,226,177,0.15); color: #69e2b1;
      font-size: 12px; font-weight: 800;
    }
    .ec-suggestion-body { color: var(--muted); font-size: 14px; line-height: 1.6; }

    /* eco-equivalents strip */
    .ec-equiv {
      display: grid; grid-template-columns: repeat(2,1fr);
      gap: 10px; margin-top: 14px;
    }
    .ec-equiv-item {
      background: rgba(255,255,255,0.04); border: 1px solid var(--line);
      border-radius: 14px; padding: 14px;
      color: var(--muted); font-size: 13px; line-height: 1.5;
    }
    .ec-equiv-item strong { color: var(--text); display: block; font-size: 16px; margin-bottom: 2px; }

    /* efficiency score gauge (pure CSS) */
    .ec-score-wrap { margin-bottom: 16px; }
    .ec-score-bar-bg {
      height: 10px; border-radius: 999px;
      background: rgba(255,255,255,0.08);
      overflow: hidden; margin-top: 6px;
    }
    .ec-score-bar-fill {
      height: 100%; border-radius: 999px;
      background: linear-gradient(90deg, var(--accent), var(--accent-2));
      transition: width 0.4s ease;
    }
    .ec-score-label {
      display: flex; justify-content: space-between;
      color: var(--muted); font-size: 13px; font-weight: 700;
    }

    /* section + doc grid */
    .ec-section { display: grid; gap: 18px; }
    .ec-section-title {
      margin: 0;
      font-family: 'Space Grotesk', sans-serif;
      font-size: 34px; font-weight: 700; letter-spacing: -0.03em; color: var(--text);
    }
    .ec-doc-grid { display: grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap: 18px; }
    .ec-doc-card { padding: 24px; }
    .ec-doc-title { margin: 0 0 10px 0; color: var(--text); font-family: 'Space Grotesk',sans-serif; font-size: 22px; font-weight: 700; }
    .ec-doc-copy  { margin: 0; color: var(--muted); font-size: 16px; line-height: 1.7; }

    .ec-about { padding: 28px; display: grid; grid-template-columns: 1.1fr 0.9fr; gap: 20px; align-items: start; }
    .ec-about-copy { color: var(--muted); font-size: 18px; line-height: 1.75; margin: 0; }

    .ec-list { display: grid; gap: 12px; margin-top: 18px; }
    .ec-list-item {
      color: var(--text); font-size: 16px; line-height: 1.6;
      padding-left: 18px; position: relative;
    }
    .ec-list-item::before {
      content: ""; position: absolute; left: 0; top: 11px;
      width: 8px; height: 8px; border-radius: 999px;
      background: linear-gradient(135deg, var(--accent), var(--accent-2));
    }

    .ec-python-box {
      background: rgba(255,255,255,0.04); border: 1px solid var(--line);
      border-radius: 22px; padding: 22px;
    }
    .ec-python-title { margin: 0 0 8px 0; color: var(--text); font-family: 'Space Grotesk',sans-serif; font-size: 22px; font-weight: 700; }
    .ec-python-copy  { margin: 0; color: var(--muted); line-height: 1.7; font-size: 16px; }
    .ec-python-pill  {
      display: inline-flex; margin-top: 16px; padding: 10px 14px; border-radius: 999px;
      background: linear-gradient(135deg, rgba(105,226,177,0.18), rgba(126,167,255,0.18));
      color: var(--text); border: 1px solid var(--line);
      font-size: 14px; font-weight: 800; letter-spacing: 0.04em; text-transform: uppercase;
    }

    .ec-footer { color: var(--muted); text-align: center; font-size: 14px; padding-top: 6px; }

    @media (max-width: 980px) {
      .ec-hero, .ec-grid, .ec-doc-grid, .ec-about { grid-template-columns: 1fr; }
      .ec-hero-title { font-size: 48px; }
      .ec-metrics, .ec-equiv { grid-template-columns: 1fr; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# Region → backend key mapping
# ─────────────────────────────────────────────────────────────────────────────

REGION_MAP = {
    "India":  "IN",
    "Global": "Default",
    "USA":    "US",
    "EU":     "EU",
}

DEFAULT_CODE = """\
def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n - 1) + fibonacci(n - 2)
"""

HIGH_IMPACT_PATTERNS = {
    "llm_api_calls", "llm_in_loop", "gpu_operations",
    "model_training", "inference_in_loop",
}

SEVERITY_DOTS = {
    "excellent":  ("🟢", "sev-excellent"),
    "good":       ("🔵", "sev-good"),
    "acceptable": ("🟡", "sev-acceptable"),
    "poor":       ("🟠", "sev-poor"),
    "critical":   ("🔴", "sev-critical"),
}

# ─────────────────────────────────────────────────────────────────────────────
# Helper — smart number formatting
# ─────────────────────────────────────────────────────────────────────────────

def _fmt(value: float, unit: str) -> str:
    """Return a human-friendly value + unit string."""
    if unit == "kg CO₂":
        if value < 0.001:
            return f"{value * 1e6:.2f} µg CO₂"
        if value < 1:
            return f"{value * 1000:.4f} g CO₂"
        return f"{value:.4f} kg CO₂"
    if unit == "kWh":
        if value < 0.001:
            return f"{value * 1000:.4f} Wh"
        return f"{value:.4f} kWh"
    if unit == "L":
        if value < 0.001:
            return f"{value * 1000:.4f} mL"
        return f"{value:.4f} L"
    if unit == "g":
        if value < 0.001:
            return f"{value * 1000:.4f} mg"
        return f"{value:.4f} g"
    return f"{value:.4f} {unit}"


# ─────────────────────────────────────────────────────────────────────────────
# LAYOUT
# ─────────────────────────────────────────────────────────────────────────────

st.markdown('<div class="ec-shell">', unsafe_allow_html=True)

# ── Nav ───────────────────────────────────────────────────────────────────────

st.markdown(
    """
    <div class="ec-nav">
      <div class="ec-brand-wrap">
        <div class="ec-brand-badge"></div>
        <div>
          <div class="ec-brand">EcoCloud</div>
          <div class="ec-nav-copy">Python carbon analysis and green code optimisation</div>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Hero ──────────────────────────────────────────────────────────────────────

hero_left, hero_right = st.columns([1.55, 0.85])

with hero_left:
    st.markdown(
        """
        <div class="ec-hero-card">
          <div class="ec-kicker">Python-only sustainable code review</div>
          <h1 class="ec-hero-title">Cleaner code,<br>lower footprint.</h1>
          <p class="ec-hero-sub">
            Upload a Python file or paste code to estimate energy, carbon, water, and
            e-waste impact using our collected dataset benchmarks — then get a 
            greener rewrite.
          </p>
          <div class="ec-hero-meta">
            <div class="ec-tag">Static analysis</div>
            <div class="ec-tag">ML carbon prediction</div>
            <div class="ec-tag">AI rewrite</div>
            <div class="ec-tag">Dataset-backed</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with hero_right:
    st.markdown(
        """
        <div class="ec-stats">
          <div class="ec-stat">
            <div class="ec-stat-label">Default region</div>
            <div class="ec-stat-value">India</div>
          </div>
          <div class="ec-stat">
            <div class="ec-stat-label">Output</div>
            <div class="ec-stat-value">Impact + Rewrite</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ── Main two-column grid ───────────────────────────────────────────────────────

st.markdown('<div class="ec-grid">', unsafe_allow_html=True)

left, right = st.columns([1.05, 0.95])

# ═══════════════════════════════════════════════════════════════════════════════
# LEFT — input panel
# ═══════════════════════════════════════════════════════════════════════════════

with left:
    st.markdown(
        """
        <div class="ec-panel">
          <h2 class="ec-panel-title">Analyze Code</h2>
          <p class="ec-panel-sub">Choose a grid region, upload a .py file, or paste Python code directly.</p>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        lang = st.selectbox("Language", ["Python"], index=0)
    with c2:
        region = st.selectbox("Region", list(REGION_MAP.keys()), index=0)

    def process_upload():
        """Callback to read uploaded file content into the text area."""
        uploaded = st.session_state.file_uploader
        if uploaded is not None:
            try:
                content = uploaded.getvalue().decode("utf-8", errors="ignore")
                st.session_state.source_text = content
            except Exception:
                st.warning("Could not read the uploaded file. Please ensure it's a valid .py file.")

    uploaded = st.file_uploader("Upload a Python file", type=["py"], on_change=process_upload, key="file_uploader")
    uploaded_text = ""
    if uploaded is not None:
        uploaded_text = uploaded.getvalue().decode("utf-8", errors="ignore")

    source_code = st.text_area(
        "Paste Python code",
        value=uploaded_text if uploaded_text else (st.session_state.source_code or DEFAULT_CODE),
        key="source_text",
    )

    b1, b2 = st.columns([1, 1])
    with b1:
        analyze_clicked = st.button("Run analysis", use_container_width=True)
    with b2:
        clear_clicked = st.button("Reset", use_container_width=True)

    st.markdown("</div>", unsafe_allow_html=True)

    # ── clear ────────────────────────────────────────────────────────────────
    if clear_clicked:
        st.session_state.source_code = ""
        st.session_state.analysis_result = None
        st.session_state.optimized_code = None
        st.rerun()

    # ── analyze ──────────────────────────────────────────────────────────────
    if analyze_clicked:
        st.session_state.source_code = source_code
        if source_code.strip():
            region_key = REGION_MAP[region]
            analyzer   = get_analyzer(region_key)
            with st.spinner("Analysing carbon footprint…"):
                result = analyzer.analyze(source_code, language="python")
            st.session_state.analysis_result = result

            # Gemini optimisation (separate spinner)
            with st.spinner("Analysing and Rewriting Optimized Code"):
                try:
                    optimized = analyzer.generate_green_code(source_code, language="python")
                except Exception:
                    optimized = None
            st.session_state.optimized_code = optimized
        else:
            st.warning("Paste or upload Python code first.")

# ═══════════════════════════════════════════════════════════════════════════════
# RIGHT — results panel
# ═══════════════════════════════════════════════════════════════════════════════

with right:
    st.markdown(
        """
        <div class="ec-panel">
          <h2 class="ec-panel-title">Results</h2>
          <p class="ec-panel-sub">Carbon impact metrics and a AI-powered green rewrite appear here after analysis.</p>
        """,
        unsafe_allow_html=True,
    )

    result    = st.session_state.analysis_result
    optimized = st.session_state.optimized_code

    if result is None:
        st.markdown(
            """
            <div class="ec-result-empty">
              <div>
                <div class="ec-empty-mark">&lt;/&gt;</div>
                <div>No analysis yet. Run the Python analyser to generate carbon-impact
                metrics and a AI-powered green rewrite.</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        cf  = result.carbon_footprint
        env = result.environmental_impact

        # ── Severity badge ────────────────────────────────────────────────────
        dot, cls = SEVERITY_DOTS.get(result.severity, ("⚪", "sev-good"))
        st.markdown(
            f'<div class="ec-severity {cls}">{dot} {result.severity.upper()}</div>',
            unsafe_allow_html=True,
        )

        # ── 4-up metric cards ─────────────────────────────────────────────────
        m1 = _fmt(cf["energy_kwh"],   "kWh")
        m2 = _fmt(cf["carbon_kg"],    "kg CO₂")
        m3 = _fmt(cf["water_liters"], "L")
        m4 = _fmt(cf["ewaste_grams"], "g")

        st.markdown(
            f"""
            <div class="ec-metrics">
              <div class="ec-metric">
                <div class="ec-metric-value">{m1}</div>
                <div class="ec-metric-label">Energy</div>
              </div>
              <div class="ec-metric">
                <div class="ec-metric-value">{m2}</div>
                <div class="ec-metric-label">CO₂ Emitted</div>
              </div>
              <div class="ec-metric">
                <div class="ec-metric-value">{m3}</div>
                <div class="ec-metric-label">Water Used</div>
              </div>
              <div class="ec-metric">
                <div class="ec-metric-value">{m4}</div>
                <div class="ec-metric-label">E-Waste</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ── Efficiency score bar ──────────────────────────────────────────────
        score = round(result.efficiency_score, 1)
        st.markdown(
            f"""
            <div class="ec-score-wrap">
              <div class="ec-score-label">
                <span>Efficiency Score</span>
                <span>{score} / 100</span>
              </div>
              <div class="ec-score-bar-bg">
                <div class="ec-score-bar-fill" style="width:{score}%"></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ── Detected patterns pills ───────────────────────────────────────────
        if result.patterns:
            pills_html = ""
            for pat in result.patterns:
                cls_extra = "high" if pat in HIGH_IMPACT_PATTERNS else ""
                label = pat.replace("_", " ")
                pills_html += f'<span class="ec-pattern-pill {cls_extra}">{label}</span>'
            st.markdown(
                f'<div class="ec-patterns">{pills_html}</div>',
                unsafe_allow_html=True,
            )

        # ── Real-world equivalents ────────────────────────────────────────────
        car_mi  = env["equivalent_car_miles"]
        trees   = env["equivalent_trees_per_year"]
        flights = env["equivalent_flight_hours"]
        home    = env["equivalent_home_kwh"]

        def _eq(val: float, unit: str, label: str) -> str:
            if val < 0.0001:
                disp = f"< 0.0001 {unit}"
            elif val < 0.01:
                disp = f"{val:.5f} {unit}"
            elif val < 1:
                disp = f"{val:.4f} {unit}"
            else:
                disp = f"{val:.3f} {unit}"
            return f'<div class="ec-equiv-item"><strong>{disp}</strong>{label}</div>'

        st.markdown(
            f"""
            <div class="ec-equiv">
              {_eq(car_mi,  "mi", "equivalent car distance")}
              {_eq(trees,   "trees/yr", "to offset this CO₂")}
              {_eq(flights, "hrs", "equivalent flight time")}
              {_eq(home,    "kWh", "equivalent home electricity")}
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ── Code metrics expander ─────────────────────────────────────────────
        with st.expander("Code metrics", expanded=False):
            m = result.metrics
            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("Lines of code",          m["lines_of_code"])
                st.metric("Cyclomatic complexity",  m["cyclomatic_complexity"])
                st.metric("Nested loops",           m["nested_loops_count"])
                st.metric("Function calls",         m["function_calls_count"])
                st.metric("Recursion depth",        m["recursion_depth"])
                st.metric("File operations",        m["file_operations"])
                st.metric("Network operations",     m["network_operations"])
                st.metric("Database queries",       m["database_queries"])
                st.metric("Imports",                m["imports_count"])
                st.metric("Exception handlers",     m["exception_handlers"])
                st.metric("Conditional branches",   m["conditional_branches"])
                st.metric("Memory allocations",     m["memory_allocations"])
            with col_b:
                st.metric("LLM API calls",          m["llm_api_calls"])
                st.metric("GPU operations",         m["gpu_operations"])
                st.metric("Model training ops",     m["model_training_ops"])
                st.metric("Model inference calls",  m["model_inference_calls"])
                st.metric("Large data ops",         m["large_data_ops"])
                st.metric("Cloud resource calls",   m["cloud_resource_calls"])
                st.metric("Unoptimised data loads", m["unoptimised_data_load"])
                st.metric("Parallel workers",       m["parallel_process_count"])
                st.metric("Regex operations",       m["regex_operations"])
                st.metric("String operations",      m["string_operations"])
                st.metric("Loop iter. (est.)",      m["loop_iterations_estimated"])
                st.metric("I/O operations",         m["io_operations_count"])

        # ── Optimisation suggestions expander ─────────────────────────────────
        if result.optimization_suggestions:
            with st.expander("Optimisation suggestions", expanded=True):
                for s in result.optimization_suggestions:
                    effort_color = {"Low": "#69e2b1", "Medium": "#f5c842", "High": "#ff8c50"}.get(
                        s["implementation_effort"], "#a9bbde"
                    )
                    st.markdown(
                        f"""
                        <div class="ec-suggestion">
                          <div class="ec-suggestion-head">
                            <span class="ec-suggestion-name">{s['optimization'].replace('_',' ').title()}
                              <span style="color:var(--muted);font-weight:400;font-size:13px;">
                                · {s['pattern'].replace('_',' ')}
                              </span>
                            </span>
                            <span class="ec-suggestion-badge">↓ {s['potential_reduction']}</span>
                          </div>
                          <div class="ec-suggestion-body">
                            <b>Issue:</b> {s['issue']}<br>
                            <b>Fix:</b> {s['solution']}<br>
                            <b>Effort:</b> <span style="color:{effort_color};font-weight:700;">{s['implementation_effort']}</span>
                          </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        # ── Optimized code expander ───────────────────────────────────────────
        if optimized:
            with st.expander("Optimised Python code", expanded=True):
                # Show warning comment separately if present
                if optimized.startswith("# WARNING:"):
                    first_line = optimized.split("\n")[0]
                    rest = "\n".join(optimized.split("\n")[1:])
                    # st.warning(first_line.replace("# WARNING: ", ""))
                    st.code(rest, language="python")
                else:
                    st.code(optimized, language="python")

                st.download_button(
                    "Download optimised Python file",
                    data=optimized,
                    file_name="optimized_green_code.py",
                    mime="text/x-python",
                    use_container_width=True,
                )

    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)  # ec-grid

# ─────────────────────────────────────────────────────────────────────────────
# HOW IT WORKS section
# ─────────────────────────────────────────────────────────────────────────────

st.markdown('<div class="ec-section">', unsafe_allow_html=True)
st.markdown('<h2 class="ec-section-title">How EcoCloud works</h2>', unsafe_allow_html=True)
st.markdown(
    """
    <div class="ec-doc-grid">
      <div class="ec-doc-card">
        <h3 class="ec-doc-title">Static feature extraction</h3>
        <p class="ec-doc-copy">
          The AST-based analyser walks every node of your Python code to count
          loops, branches, recursion, I/O, regex, LLM API calls, GPU operations,
          model training/inference, cloud SDK calls, and 16 other signals —
          24 features in total.
        </p>
      </div>
      <div class="ec-doc-card">
        <h3 class="ec-doc-title">Dataset-backed carbon prediction</h3>
        <p class="ec-doc-copy">
          A Gradient Boosting model trained on 1,000 real-world energy and carbon
          measurements across ten code categories predicts energy (kWh), CO₂ (kg),
          water (L), and e-waste (g) from the extracted features.
          A heuristic model covers cases where the ML model is unavailable.
        </p>
      </div>
      <div class="ec-doc-card">
        <h3 class="ec-doc-title">AI green rewrite</h3>
        <p class="ec-doc-copy">
          The detected inefficient patterns are sent to the AI model along with your code.
          The AI rewrites it to minimise energy use — batching LLM calls, adding
          memoisation, vectorising loops — while keeping behaviour identical.
        </p>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown("</div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# ABOUT section
# ─────────────────────────────────────────────────────────────────────────────

st.markdown('<div class="ec-about">', unsafe_allow_html=True)
st.markdown(
    """
    <div>
      <h2 class="ec-section-title" style="margin-top:0; font-size:34px;">About this build</h2>
      <p class="ec-about-copy">
        EcoCloud is intentionally focused: one language, one clear analysis flow,
        and one place to get your optimised Python output. That makes the product
        easier to trust and easier to use.
      </p>
      <div class="ec-list">
        <div class="ec-list-item">Python-only analysis using a 24-feature AST extractor.</div>
        <div class="ec-list-item">Carbon predictions backed by 1,000-row collected energy dataset — no proxy values.</div>
        <div class="ec-list-item">Modern patterns detected: LLM API calls, GPU ops, model training &amp; inference.</div>
        <div class="ec-list-item">Severity re-calibrated for small scripts (micro-gram precision).</div>
        <div class="ec-list-item">Green rewrite powered by Gemini — context-aware, not rule-based.</div>
      </div>
    </div>
    <div class="ec-python-box">
      <div class="ec-python-pill">Supported Languages: Python</div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown("</div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(
    """
    <div class="ec-footer">
      EcoCloud 2026 · Sustainable computing for Python workflows
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("</div>", unsafe_allow_html=True)  # ec-shell
