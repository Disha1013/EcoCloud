#!/usr/bin/env python3
"""
EcoCloud — Model Training Pipeline
====================================
Trains all four model backends and picks the best one as the default.

Usage:
    python scripts/train_model.py           # train all, save best
    python scripts/train_model.py --quick   # random_forest only
"""

import sys
import argparse
import json
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score

from models.ml_models import CarbonFootprintMLModel, ML_FEATURE_ORDER
from config.settings import config
from utils.logger import logger


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_data(csv_path: Path):
    df = pd.read_csv(csv_path)
    logger.info(f"Loaded {len(df)} rows from {csv_path}")

    # Keep only the 24 ML features that exist in the CSV
    available = [f for f in ML_FEATURE_ORDER if f in df.columns]
    missing   = [f for f in ML_FEATURE_ORDER if f not in df.columns]
    if missing:
        logger.warning(f"Missing feature columns (will be zero-filled): {missing}")
        for m in missing:
            df[m] = 0

    X = df[ML_FEATURE_ORDER].values.astype(float)
    y = df["carbon_kg"].values.astype(float)

    logger.info(
        f"Feature matrix: {X.shape}  |  "
        f"carbon_kg  min={y.min():.6f}  max={y.max():.4f}  mean={y.mean():.4f}"
    )
    return X, y, df


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train_all(X, y, backends=None):
    if backends is None:
        backends = CarbonFootprintMLModel.SUPPORTED_BACKENDS

    results   = {}
    model_map = {}

    for backend in backends:
        logger.info(f"\n{'─'*50}")
        logger.info(f"Training: {backend}")
        m = CarbonFootprintMLModel(model_type=backend)
        try:
            metrics = m.train(X, y)
            logger.info(
                f"  RMSE={metrics['rmse']:.6f}  MAE={metrics['mae']:.6f}  R²={metrics['r2']:.4f}"
            )
            results[backend]   = metrics
            model_map[backend] = m
        except Exception as exc:
            logger.error(f"  FAILED: {exc}")

    return results, model_map


# ─────────────────────────────────────────────────────────────────────────────
# Save
# ─────────────────────────────────────────────────────────────────────────────

def save_models(model_map, results, model_dir: Path):
    model_dir.mkdir(parents=True, exist_ok=True)

    # Save each model
    for name, m in model_map.items():
        out = model_dir / f"carbon_{name}.pkl"
        m.save(out)
        logger.info(f"Saved {name} → {out}")

    # Identify best model (highest R²)
    best_name = max(results, key=lambda k: results[k].get("r2", -1))
    best_m    = model_map[best_name]

    # Save best model also as the default path
    default_path = Path(config.MODEL_PATHS["carbon_footprint"])
    best_m.save(default_path)
    logger.info(f"\nBest model: {best_name}  (R²={results[best_name]['r2']:.4f})")
    logger.info(f"Saved as default model → {default_path}")

    # Persist comparison table as JSON
    summary_path = model_dir / "training_results.json"
    with open(summary_path, "w") as f:
        json.dump({"best_model": best_name, "results": results}, f, indent=2)
    logger.info(f"Results summary → {summary_path}")

    return best_name


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="EcoCloud model trainer")
    parser.add_argument("--quick", action="store_true",
                        help="Train random_forest only (fast)")
    parser.add_argument("train", help="Train / retrain ML models")
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("EcoCloud — Model Training Pipeline")
    logger.info("=" * 60)

    csv_path = project_root / "data" / "raw" / "energy_metrics.csv"
    X, y, df = load_data(csv_path)

    backends = ["random_forest"] if args.quick else None
    results, model_map = train_all(X, y, backends)

    if not model_map:
        logger.error("All models failed to train.")
        return 1

    best = save_models(model_map, results, Path(config.MODEL_PATHS["carbon_footprint"]).parent)

    # Feature importance from tree-based best model
    best_m = model_map[best]
    importance = best_m.get_feature_importance()
    if importance:
        logger.info("\nTop 10 Important Features:")
        logger.info("─" * 50)
        for feat, score in sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10]:
            logger.info(f"  {feat:<35} {score:.5f}")

    logger.info("\n" + "=" * 60)
    logger.info("✓ Training complete")
    logger.info("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
