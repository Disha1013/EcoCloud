"""Tests for ML models — stdlib unittest only."""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from models.ml_models import CarbonFootprintMLModel, HeuristicModel, ML_FEATURE_ORDER


def _feats(loc=50, llm=0, gpu=0, train=0):
    d = {f: 0 for f in ML_FEATURE_ORDER}
    d.update(lines_of_code=loc, cyclomatic_complexity=3,
             imports_count=2, llm_api_calls=llm,
             gpu_operations=gpu, model_training_ops=train)
    return d


def _dataset(n=60):
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 10, size=(n, len(ML_FEATURE_ORDER)))
    X[:, 0] = rng.integers(1, 200, size=n)
    y = 0.01 * X[:, 0] + rng.uniform(0, 0.1, size=n)
    return X, y


class TestHeuristic(unittest.TestCase):
    def test_non_negative(self):
        r = HeuristicModel.calculate_carbon_footprint(_feats(loc=10))
        for k in ("carbon_kg","energy_kwh","water_liters","ewaste_grams"):
            self.assertGreaterEqual(r[k], 0, k)

    def test_llm_increases_carbon(self):
        base = HeuristicModel.calculate_carbon_footprint(_feats(loc=20))["carbon_kg"]
        llm  = HeuristicModel.calculate_carbon_footprint(_feats(loc=20, llm=5))["carbon_kg"]
        self.assertGreater(llm, base)

    def test_gpu_increases_carbon(self):
        base = HeuristicModel.calculate_carbon_footprint(_feats(loc=20))["carbon_kg"]
        gpu  = HeuristicModel.calculate_carbon_footprint(_feats(loc=20, gpu=5))["carbon_kg"]
        self.assertGreater(gpu, base)

    def test_training_most_expensive(self):
        plain = HeuristicModel.calculate_carbon_footprint(_feats(loc=20))["carbon_kg"]
        train = HeuristicModel.calculate_carbon_footprint(_feats(loc=20, train=3))["carbon_kg"]
        self.assertGreater(train, plain)


class TestMLModel(unittest.TestCase):
    def _trained(self, backend="random_forest"):
        X, y = _dataset()
        m = CarbonFootprintMLModel(model_type=backend)
        m.train(X, y)
        return m

    def test_all_backends_train(self):
        for b in CarbonFootprintMLModel.SUPPORTED_BACKENDS:
            with self.subTest(backend=b):
                m = self._trained(b)
                self.assertTrue(m.is_trained)
                pred = m.predict(_feats(loc=30))
                self.assertGreaterEqual(pred, 0)

    def test_invalid_backend(self):
        with self.assertRaises(ValueError):
            CarbonFootprintMLModel(model_type="bad_name")

    def test_predict_before_train_raises(self):
        m = CarbonFootprintMLModel()
        with self.assertRaises(ValueError):
            m.predict(_feats())

    def test_feature_importance(self):
        m = self._trained("random_forest")
        imp = m.get_feature_importance()
        self.assertEqual(len(imp), len(ML_FEATURE_ORDER))
        self.assertTrue(all(v >= 0 for v in imp.values()))

    def test_tiny_code_positive(self):
        m = self._trained("gradient_boost")
        self.assertGreater(m.predict(_feats(loc=1)), 0)

    def test_save_load(self):
        import tempfile, os
        m = self._trained("extra_trees")
        p1 = m.predict(_feats(loc=50))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.pkl"
            m.save(path)
            m2 = CarbonFootprintMLModel(model_type="extra_trees")
            m2.load(path)
            p2 = m2.predict(_feats(loc=50))
        self.assertAlmostEqual(p1, p2, places=9)

    def test_train_returns_metrics(self):
        X, y = _dataset()
        m = CarbonFootprintMLModel()
        metrics = m.train(X, y)
        for k in ("rmse","mae","r2"):
            self.assertIn(k, metrics)


if __name__ == "__main__":
    unittest.main()
