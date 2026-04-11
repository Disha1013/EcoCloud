#!/usr/bin/env python3
"""
EcoCloud — Model Evaluation & Plot Generation
==============================================
Evaluates all trained model backends against the held-out test set
and produces publication-quality matplotlib/seaborn plots.

Outputs (saved to  trained_models/evaluation/):
  • comparison_bar.png        — RMSE / MAE / R² bar chart across models
  • actual_vs_predicted.png   — scatter plot (best model)
  • residuals.png             — residual distribution (best model)
  • feature_importance.png    — top-15 feature importances (best tree model)
  • extrapolation.png         — predicted carbon vs LOC for tiny code samples
  • learning_curve.png        — training-set-size vs RMSE (random forest)

Usage:
    python scripts/evaluate_models.py
"""

import sys
import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from models.ml_models import CarbonFootprintMLModel, ML_FEATURE_ORDER
from config.settings  import config
from utils.logger     import logger


sns.set_theme(style="whitegrid", palette="muted")
PALETTE = sns.color_palette("Set2", 8)

EVAL_DIR = Path(config.MODEL_PATHS["carbon_footprint"]).parent / "evaluation"
EVAL_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH  = project_root / "data" / "raw" / "energy_metrics.csv"
MODEL_DIR = Path(config.MODEL_PATHS["carbon_footprint"]).parent


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_data():
    df = pd.read_csv(CSV_PATH)
    for f in ML_FEATURE_ORDER:
        if f not in df.columns:
            df[f] = 0
    X = df[ML_FEATURE_ORDER].values.astype(float)
    y = df["carbon_kg"].values.astype(float)
    return X, y, df


def load_or_train_model(name, X, y):
    pkl = MODEL_DIR / f"carbon_{name}.pkl"
    m   = CarbonFootprintMLModel(model_type=name)
    if pkl.exists():
        try:
            m.load(pkl)
            logger.info(f"Loaded {name} from {pkl}")
            return m
        except Exception:
            pass
    logger.info(f"Training {name}…")
    m.train(X, y)
    m.save(pkl)
    return m


def evaluate_model(m, X, y):
    """Evaluate in original carbon space on 20 % hold-out."""
    _, X_te, _, y_te = train_test_split(X, y, test_size=0.20, random_state=42)
    X_te_s   = m.scaler.transform(X_te)
    pred_t   = m.model.predict(X_te_s)
    pred_log = m.target_scaler.inverse_transform(pred_t.reshape(-1,1)).ravel()
    y_pred   = np.maximum(np.expm1(np.clip(pred_log, -30, 30)), 0)
    rmse = float(np.sqrt(mean_squared_error(y_te, y_pred)))
    mae  = float(mean_absolute_error(y_te, y_pred))
    r2   = float(r2_score(y_te, y_pred))
    return {"rmse": rmse, "mae": mae, "r2": r2, "y_te": y_te, "y_pred": y_pred}


# ─────────────────────────────────────────────────────────────────────────────
# Plot 1 — Model comparison bar chart
# ─────────────────────────────────────────────────────────────────────────────

def plot_comparison(metrics_dict):
    names  = list(metrics_dict.keys())
    rmses  = [metrics_dict[n]["rmse"] for n in names]
    maes   = [metrics_dict[n]["mae"]  for n in names]
    r2s    = [metrics_dict[n]["r2"]   for n in names]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle("Model Comparison — Carbon Footprint Prediction", fontsize=14, fontweight="bold")

    x   = np.arange(len(names))
    bar_kw = dict(width=0.5, edgecolor="white", linewidth=1.2)

    for ax, vals, label, col in zip(
        axes,
        [rmses, maes, r2s],
        ["RMSE (kg CO₂)", "MAE (kg CO₂)", "R² Score"],
        [PALETTE[0], PALETTE[1], PALETTE[2]],
    ):
        bars = ax.bar(x, vals, color=col, **bar_kw)
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=15, ha="right")
        ax.set_title(label); ax.set_ylabel(label)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(vals)*0.01,
                    f"{v:.4f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    out = EVAL_DIR / "comparison_bar.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 2 — Actual vs Predicted (best model)
# ─────────────────────────────────────────────────────────────────────────────

def plot_actual_vs_predicted(y_te, y_pred, model_name):
    fig, ax = plt.subplots(figsize=(7, 7))

    ax.scatter(y_te, y_pred, alpha=0.45, s=20, color=PALETTE[3], label="Samples")
    lo = min(y_te.min(), y_pred.min()) * 0.9
    hi = max(y_te.max(), y_pred.max()) * 1.1
    ax.plot([lo, hi], [lo, hi], "r--", lw=1.5, label="Perfect fit")
    ax.set_xlabel("Actual Carbon (kg CO₂)")
    ax.set_ylabel("Predicted Carbon (kg CO₂)")
    ax.set_title(f"Actual vs Predicted — {model_name}")
    ax.legend()

    r2   = r2_score(y_te, y_pred)
    rmse = np.sqrt(mean_squared_error(y_te, y_pred))
    ax.text(0.05, 0.92, f"R² = {r2:.4f}\nRMSE = {rmse:.5f}",
            transform=ax.transAxes, fontsize=10,
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    plt.tight_layout()
    out = EVAL_DIR / "actual_vs_predicted.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 3 — Residuals
# ─────────────────────────────────────────────────────────────────────────────

def plot_residuals(y_te, y_pred, model_name):
    residuals = y_te - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Residual Analysis — {model_name}", fontsize=13, fontweight="bold")

    axes[0].scatter(y_pred, residuals, alpha=0.4, s=18, color=PALETTE[4])
    axes[0].axhline(0, color="red", lw=1.5, linestyle="--")
    axes[0].set_xlabel("Predicted Carbon (kg CO₂)")
    axes[0].set_ylabel("Residual (actual − predicted)")
    axes[0].set_title("Residuals vs Predicted")

    sns.histplot(residuals, kde=True, ax=axes[1], color=PALETTE[5], bins=40)
    axes[1].axvline(0, color="red", lw=1.5, linestyle="--")
    axes[1].set_xlabel("Residual (kg CO₂)")
    axes[1].set_title("Residual Distribution")

    plt.tight_layout()
    out = EVAL_DIR / "residuals.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 4 — Feature importance
# ─────────────────────────────────────────────────────────────────────────────

def plot_feature_importance(model, model_name, top_n=15):
    imp = model.get_feature_importance()
    if not imp:
        logger.warning(f"{model_name} has no feature_importances_; skipping.")
        return

    items = sorted(imp.items(), key=lambda x: x[1], reverse=True)[:top_n]
    feats, scores = zip(*items)

    fig, ax = plt.subplots(figsize=(9, 6))
    colors  = PALETTE * (top_n // len(PALETTE) + 1)
    ax.barh(range(len(feats)), scores, color=colors[:len(feats)], edgecolor="white")
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels(feats)
    ax.invert_yaxis()
    ax.set_xlabel("Importance Score")
    ax.set_title(f"Top {top_n} Feature Importances — {model_name}", fontweight="bold")

    plt.tight_layout()
    out = EVAL_DIR / "feature_importance.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 5 — Extrapolation: tiny code (1–30 LOC)
# ─────────────────────────────────────────────────────────────────────────────

def plot_extrapolation(models_dict):
    """
    Show how each model handles LOC = 1 … 30 (below training distribution
    for many categories). All other features = 0 (minimal code snippet).
    """
    loc_range = np.arange(1, 31)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set_title("Extrapolation: Predicted Carbon vs Lines of Code (tiny scripts)", fontweight="bold")

    for (name, m), color in zip(models_dict.items(), PALETTE):
        if not m.is_trained:
            continue
        preds = []
        for loc in loc_range:
            fd = {f: 0 for f in ML_FEATURE_ORDER}
            fd["lines_of_code"] = int(loc)
            fd["cyclomatic_complexity"] = 1
            fd["imports_count"] = 1
            try:
                preds.append(m.predict(fd) * 1000)   # display in grams
            except Exception:
                preds.append(0)
        ax.plot(loc_range, preds, label=name, marker="o", markersize=4, color=color)

    ax.set_xlabel("Lines of Code")
    ax.set_ylabel("Predicted Carbon (g CO₂)")
    ax.legend()
    ax.set_yscale("log")
    plt.tight_layout()
    out = EVAL_DIR / "extrapolation.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 6 — Learning curve
# ─────────────────────────────────────────────────────────────────────────────

def plot_learning_curve(X, y, model_name="gradient_boost"):
    m = CarbonFootprintMLModel(model_type=model_name)

    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import QuantileTransformer, FunctionTransformer

    # We need a simple pipeline for learning_curve (no target transform support)
    # Use the raw sklearn model + feature scaler only
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model",  RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)),
    ])

    y_log = np.log1p(y)
    train_sizes = np.linspace(0.10, 1.0, 8)

    train_sz, train_sc, val_sc = learning_curve(
        pipe, X, y_log,
        cv=4,
        train_sizes=train_sizes,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )

    train_rmse = -train_sc.mean(axis=1)
    val_rmse   = -val_sc.mean(axis=1)
    train_std  = train_sc.std(axis=1)
    val_std    = val_sc.std(axis=1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(train_sz, train_rmse, "o-", color=PALETTE[0], label="Train RMSE (log1p)")
    ax.fill_between(train_sz, train_rmse - train_std, train_rmse + train_std,
                    alpha=0.2, color=PALETTE[0])
    ax.plot(train_sz, val_rmse,   "s-", color=PALETTE[1], label="Validation RMSE (log1p)")
    ax.fill_between(train_sz, val_rmse - val_std, val_rmse + val_std,
                    alpha=0.2, color=PALETTE[1])
    ax.set_xlabel("Training Samples")
    ax.set_ylabel("RMSE (log1p space)")
    ax.set_title(f"Learning Curve — {model_name}", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    out = EVAL_DIR / "learning_curve.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    logger.info("=" * 60)
    logger.info("EcoCloud — Model Evaluation")
    logger.info("=" * 60)

    X, y, df = load_data()

    backends = CarbonFootprintMLModel.SUPPORTED_BACKENDS
    models_dict  = {}
    metrics_dict = {}

    for name in backends:
        m = load_or_train_model(name, X, y)
        ev = evaluate_model(m, X, y)
        models_dict[name]  = m
        metrics_dict[name] = ev
        logger.info(
            f"{name:20s}  RMSE={ev['rmse']:.6f}  MAE={ev['mae']:.6f}  R²={ev['r2']:.4f}"
        )

    # Best by R²
    best_name = max(metrics_dict, key=lambda k: metrics_dict[k]["r2"])
    best_ev   = metrics_dict[best_name]
    best_m    = models_dict[best_name]
    logger.info(f"\nBest model: {best_name}  R²={best_ev['r2']:.4f}")

    # ── Generate all plots ────────────────────────────────────────────────────
    logger.info("\nGenerating plots…")

    plot_comparison(metrics_dict)
    plot_actual_vs_predicted(best_ev["y_te"], best_ev["y_pred"], best_name)
    plot_residuals(best_ev["y_te"], best_ev["y_pred"], best_name)
    plot_feature_importance(best_m, best_name)
    plot_extrapolation(models_dict)
    plot_learning_curve(X, y, best_name)

    # ── Print final table ─────────────────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info(f"{'Model':<22} {'RMSE':>10} {'MAE':>10} {'R²':>8}")
    logger.info("─" * 55)
    for name in backends:
        ev = metrics_dict[name]
        marker = " ★" if name == best_name else ""
        logger.info(
            f"{name:<22} {ev['rmse']:>10.6f} {ev['mae']:>10.6f} {ev['r2']:>8.4f}{marker}"
        )
    logger.info("=" * 60)
    logger.info(f"\nAll plots saved to: {EVAL_DIR}")
    logger.info("✓ Evaluation complete")


if __name__ == "__main__":
    main()
