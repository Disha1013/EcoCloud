"""
ML Models for Carbon Footprint Prediction
==========================================

Models provided
───────────────
1. CarbonFootprintMLModel  — wrapper that can hold any sklearn regressor
   Supported backends:
     • random_forest    — RandomForestRegressor (default, good extrapolation)
     • gradient_boost   — GradientBoostingRegressor (lower variance, smooth)
     • extra_trees      — ExtraTreesRegressor (fastest, handles outliers)
     • mlp              — MLPRegressor deep net (can extrapolate non-linearly)

2. HeuristicModel          — rule-based fallback (no training required)

Extrapolation design
────────────────────
Tree ensembles naturally flat-line outside training range.  To handle
small LOC inputs (1–20 lines) not well represented in training data we:
  • Apply a physics-inspired baseline multiplier *on top of* the ML prediction
    when the predicted value would be unrealistically zero.
  • Use QuantileTransformer on the target (log1p-like) so the model learns
    relative scale rather than absolute magnitude, enabling smoother
    extrapolation down to near-zero LOC.
"""

import numpy as np
import pickle
from pathlib import Path
from typing import Dict, Any

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    ExtraTreesRegressor,
)
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error


# ─────────────────────────────────────────────────────────────────────────────
# Feature ordering (must match generate_dataset and feature extractor)
# ─────────────────────────────────────────────────────────────────────────────

ML_FEATURE_ORDER = [
    "lines_of_code", "cyclomatic_complexity", "nested_loops_count",
    "function_calls_count", "io_operations_count", "recursion_depth",
    "memory_allocations", "string_operations", "regex_operations",
    "file_operations", "network_operations", "database_queries",
    "loop_iterations_estimated", "conditional_branches", "exception_handlers",
    "imports_count",
    # modern carbon-intensive
    "llm_api_calls", "gpu_operations", "model_training_ops",
    "model_inference_calls", "large_data_ops", "cloud_resource_calls",
    "unoptimised_data_load", "parallel_process_count",
]

# Minimum plausible carbon per line (kWh-based floor, region-agnostic)
_BASE_KWH_PER_LINE  = 0.000025
_CARBON_INTENSITY   = 0.4          # kg CO2 per kWh (global average)


class CarbonFootprintMLModel:
    """
    Carbon prediction model wrapping various sklearn backends.

    Extrapolation: uses a QuantileTransformer on the log1p of targets,
    plus a physics floor so tiny scripts never return exactly 0.
    """

    SUPPORTED_BACKENDS = ("random_forest", "gradient_boost", "extra_trees", "mlp")

    def __init__(self, model_type: str = "random_forest"):
        if model_type not in self.SUPPORTED_BACKENDS:
            raise ValueError(
                f"model_type must be one of {self.SUPPORTED_BACKENDS}, got '{model_type}'"
            )
        self.model_type   = model_type
        self.model        = None
        self.scaler       = StandardScaler()
        self.target_scaler= QuantileTransformer(
            output_distribution="normal", n_quantiles=200, random_state=42
        )
        self.feature_names = ML_FEATURE_ORDER[:]
        self.is_trained    = False
        self._build_model()

    # ── Construction ──────────────────────────────────────────────────────────

    def _build_model(self):
        if self.model_type == "random_forest":
            self.model = RandomForestRegressor(
                n_estimators=300,
                max_depth=None,
                min_samples_leaf=2,
                max_features="sqrt",
                random_state=42,
                n_jobs=-1,
            )
        elif self.model_type == "gradient_boost":
            self.model = GradientBoostingRegressor(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                min_samples_leaf=3,
                random_state=42,
            )
        elif self.model_type == "extra_trees":
            self.model = ExtraTreesRegressor(
                n_estimators=300,
                max_depth=None,
                min_samples_leaf=2,
                max_features="sqrt",
                random_state=42,
                n_jobs=-1,
            )
        elif self.model_type == "mlp":
            self.model = MLPRegressor(
                hidden_layer_sizes=(256, 128, 64, 32),
                activation="relu",
                solver="adam",
                learning_rate="adaptive",
                learning_rate_init=0.001,
                max_iter=500,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=20,
                random_state=42,
            )

    # ── Training ──────────────────────────────────────────────────────────────

    def train(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """
        Train the model.

        Args:
            X: Feature matrix  (n_samples, n_features)
            y: Target values   (carbon_kg)

        Returns:
            Dict with evaluation metrics on the held-out test set.
        """
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.20, random_state=42
        )

        # Scale features
        X_tr_s = self.scaler.fit_transform(X_tr)
        X_te_s = self.scaler.transform(X_te)

        # Transform targets to quasi-normal space for better extrapolation
        y_tr_log = np.log1p(y_tr).reshape(-1, 1)
        y_te_log = np.log1p(y_te).reshape(-1, 1)
        y_tr_t   = self.target_scaler.fit_transform(y_tr_log).ravel()

        self.model.fit(X_tr_s, y_tr_t)

        # Evaluate in original space
        y_pred_t = self.model.predict(X_te_s)
        y_pred_log = self.target_scaler.inverse_transform(
            y_pred_t.reshape(-1, 1)
        ).ravel()
        y_pred = np.expm1(np.clip(y_pred_log, -30, 30))
        y_pred = np.maximum(y_pred, 0)

        mse  = mean_squared_error(y_te, y_pred)
        rmse = np.sqrt(mse)
        mae  = mean_absolute_error(y_te, y_pred)
        r2   = r2_score(y_te, y_pred)

        self.is_trained = True

        return {
            "mse": float(mse), "rmse": float(rmse),
            "mae": float(mae), "r2":   float(r2),
            "train_samples": len(X_tr), "test_samples": len(X_te),
        }

    # ── Prediction ────────────────────────────────────────────────────────────

    def predict(self, features_dict: Dict[str, Any]) -> float:
        """
        Predict carbon footprint (kg CO2) for a single code sample.

        Args:
            features_dict: Dict with feature names → values.

        Returns:
            Non-negative float (kg CO2).
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction.")

        X = self._dict_to_array(features_dict)
        X_s = self.scaler.transform(X)

        pred_t   = self.model.predict(X_s)
        pred_log = self.target_scaler.inverse_transform(
            pred_t.reshape(-1, 1)
        ).ravel()
        pred     = float(np.expm1(np.clip(pred_log[0], -30, 30)))

        # Physics floor: ensure tiny code gets at least a baseline estimate
        loc   = features_dict.get("lines_of_code", 1)
        floor = loc * _BASE_KWH_PER_LINE * _CARBON_INTENSITY
        return max(pred, floor * 0.5)  # soft floor (50 % of physics baseline)

    def predict_batch(self, features_list) -> np.ndarray:
        """Batch prediction — returns array of carbon_kg values."""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction.")

        X = np.array([
            self._dict_to_array(f).ravel() for f in features_list
        ])
        X_s = self.scaler.transform(X)
        pred_t   = self.model.predict(X_s)
        pred_log = self.target_scaler.inverse_transform(
            pred_t.reshape(-1, 1)
        ).ravel()
        preds = np.expm1(np.clip(pred_log, -30, 30))
        return np.maximum(preds, 0)

    # ── Feature importance ────────────────────────────────────────────────────

    def get_feature_importance(self) -> Dict[str, float]:
        if not self.is_trained:
            raise ValueError("Model must be trained first.")
        if not hasattr(self.model, "feature_importances_"):
            return {}       # MLP doesn't expose importances
        importances = self.model.feature_importances_
        return dict(zip(self.feature_names, importances.tolist()))

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, filepath: Path):
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "wb") as f:
            pickle.dump({
                "model":          self.model,
                "scaler":         self.scaler,
                "target_scaler":  self.target_scaler,
                "model_type":     self.model_type,
                "feature_names":  self.feature_names,
                "is_trained":     self.is_trained,
            }, f)

    def load(self, filepath: Path):
        filepath = Path(filepath)
        with open(filepath, "rb") as f:
            data = pickle.load(f)
        self.model         = data["model"]
        self.scaler        = data["scaler"]
        self.target_scaler = data["target_scaler"]
        self.model_type    = data["model_type"]
        self.feature_names = data.get("feature_names", ML_FEATURE_ORDER[:])
        self.is_trained    = data["is_trained"]

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _dict_to_array(self, d: Dict[str, Any]) -> np.ndarray:
        return np.array([[d.get(f, 0) for f in self.feature_names]])


# ─────────────────────────────────────────────────────────────────────────────
# Energy Consumption Model (secondary — energy in kWh)
# ─────────────────────────────────────────────────────────────────────────────

class EnergyConsumptionModel:
    """Thin wrapper for predicting energy (kWh) — mirrors CarbonFootprintMLModel."""

    def __init__(self):
        self.inner = CarbonFootprintMLModel("random_forest")

    def train(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        return self.inner.train(X, y)

    def predict(self, features_dict: Dict) -> float:
        # energy ≈ carbon / avg_carbon_intensity
        carbon = self.inner.predict(features_dict)
        return carbon / _CARBON_INTENSITY


# ─────────────────────────────────────────────────────────────────────────────
# Heuristic fallback
# ─────────────────────────────────────────────────────────────────────────────

class HeuristicModel:
    """
    Rule-based carbon estimator.
    Used when no trained ML model is available.

    Extended with modern carbon-intensive operation weights.
    """

    BASE_ENERGY_PER_LINE = _BASE_KWH_PER_LINE

    ENERGY_WEIGHTS = {
        # classical
        "nested_loops_count":        0.00015,
        "recursion_depth":           0.00010,
        "file_operations":           0.00008,
        "network_operations":        0.00012,
        "database_queries":          0.00010,
        "regex_operations":          0.00008,
        "string_operations":         0.00003,
        "loop_iterations_estimated": 0.0000005,
        "cyclomatic_complexity":     0.000005,
        "function_calls_count":      0.000002,
        # modern
        "llm_api_calls":             0.050,
        "gpu_operations":            0.002,
        "model_training_ops":        0.200,
        "model_inference_calls":     0.005,
        "large_data_ops":            0.001,
        "cloud_resource_calls":      0.0008,
        "unoptimised_data_load":     0.0005,
        "parallel_process_count":    0.0008,
    }

    @staticmethod
    def calculate_carbon_footprint(
        features: Dict[str, Any],
        region: str = "Default",
    ) -> Dict[str, float]:
        from config.settings import config  # avoid circular at module load

        lines  = max(features.get("lines_of_code", 1), 1)
        energy = HeuristicModel.BASE_ENERGY_PER_LINE * lines

        for feat, w in HeuristicModel.ENERGY_WEIGHTS.items():
            energy += w * features.get(feat, 0)

        energy     = max(energy, 1e-9)
        ci         = config.CARBON_INTENSITY.get(region, _CARBON_INTENSITY)
        carbon_kg  = energy * ci
        water      = energy * 1.5
        ewaste     = energy * 0.02

        return {
            "energy_kwh":   round(energy,    6),
            "carbon_kg":    round(carbon_kg, 6),
            "water_liters": round(water,     6),
            "ewaste_grams": round(ewaste,    6),
            "method":       "heuristic",
        }
