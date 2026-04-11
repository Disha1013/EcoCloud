"""
EcoCloud — application settings.
All Flask-specific session/DB/cookie keys removed.
"""

import os
from pathlib import Path

# ── Directory layout ──────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = BASE_DIR / "data"
MODEL_DIR  = BASE_DIR / "trained_models"
LOG_DIR    = BASE_DIR / "logs"
RESULT_DIR = BASE_DIR / "results"

for _d in [DATA_DIR / "raw", DATA_DIR / "processed",
           MODEL_DIR, LOG_DIR, RESULT_DIR]:
    _d.mkdir(parents=True, exist_ok=True)


class Config:
    """Shared application configuration."""

    # ── Security ──────────────────────────────────────────────────────────────
    SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret-key-change-in-production")
    DEBUG      = False

    # ── Code limits ───────────────────────────────────────────────────────────
    MAX_CODE_LENGTH = 50_000   # characters
    MIN_CODE_LENGTH = 5        # characters

    # ── Models ────────────────────────────────────────────────────────────────
    MODEL_PATHS = {
        "carbon_footprint": MODEL_DIR / "carbon_footprint_model.pkl",
    }

    # ── Analysis ──────────────────────────────────────────────────────────────
    CARBON_CALCULATION_METHOD = "ml"   # 'ml' or 'heuristic'
    INCLUDE_WATER_USAGE       = True
    INCLUDE_EWASTE            = True

    # ── Regional carbon intensity (kg CO₂ / kWh) ─────────────────────────────
    CARBON_INTENSITY = {
        "US":      0.385,
        "UK":      0.197,
        "EU":      0.252,
        "CN":      0.556,
        "IN":      0.656,
        "AU":      0.685,
        "JP":      0.495,
        "Default": 0.400,
    }

    # ── Streamlit ─────────────────────────────────────────────────────────────
    STREAMLIT_PORT = int(os.getenv("STREAMLIT_PORT", 8501))

    # ── REST API (optional) ───────────────────────────────────────────────────
    API_RATE_LIMIT = 100   # requests / hour

    # ── Directories exposed as strings (for backward-compat imports) ──────────
    RESULT_DIR = str(RESULT_DIR)
    LOG_DIR    = str(LOG_DIR)

    # ── Logging ───────────────────────────────────────────────────────────────
    LOG_LEVEL  = os.getenv("LOG_LEVEL", "INFO")
    LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    LOG_FILE   = LOG_DIR + "/app.log"

    # ── GEMINI API ────────────────────────────────────────────────────────────
    GEMINI_API_KEY = os.getenv("GEIMINI_API_KEY", "")


class DevelopmentConfig(Config):
    DEBUG = True


class ProductionConfig(Config):
    DEBUG = False


# Pick config based on environment variable (defaults to development)
_env = os.getenv("ECOCLOUD_ENV", "development").lower()
config = ProductionConfig if _env == "production" else DevelopmentConfig
