"""Tests for CodeAnalyzer — stdlib unittest only."""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.code_analyzer import CodeAnalyzer, CodeAnalysisResult

SIMPLE = "def add(a, b):\n    return a + b\n"
NESTED = """
def find_dups(arr):
    result = []
    for i in range(len(arr)):
        for j in range(i + 1, len(arr)):
            if arr[i] == arr[j]:
                result.append(arr[i])
    return result
"""
LLM = """
import openai
def ask(items):
    out = []
    for item in items:
        r = openai.chat.completions.create(
            model='gpt-4', messages=[{'role':'user','content':item}])
        out.append(r.choices[0].message.content)
    return out
"""

class TestCodeAnalyzer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.az = CodeAnalyzer(model_type="heuristic", region="Default")

    def test_returns_result(self):
        r = self.az.analyze(SIMPLE)
        self.assertIsInstance(r, CodeAnalysisResult)

    def test_loc_positive(self):
        r = self.az.analyze(SIMPLE)
        self.assertGreaterEqual(r.lines_of_code, 1)

    def test_severity_valid(self):
        r = self.az.analyze(SIMPLE)
        self.assertIn(r.severity, ("excellent","good","acceptable","poor","critical"))

    def test_efficiency_range(self):
        r = self.az.analyze(SIMPLE)
        self.assertGreaterEqual(r.efficiency_score, 0)
        self.assertLessEqual(r.efficiency_score, 100)

    def test_carbon_non_negative(self):
        r = self.az.analyze(SIMPLE)
        self.assertGreaterEqual(r.carbon_footprint["carbon_kg"], 0)
        self.assertGreaterEqual(r.carbon_footprint["energy_kwh"], 0)
        self.assertGreaterEqual(r.carbon_footprint["water_liters"], 0)
        self.assertGreaterEqual(r.carbon_footprint["ewaste_grams"], 0)

    def test_nested_loops_detected(self):
        r = self.az.analyze(NESTED)
        self.assertGreaterEqual(r.metrics["nested_loops_count"], 1)
        self.assertIn("nested_loops", r.patterns)

    def test_llm_pattern_detected(self):
        r = self.az.analyze(LLM)
        self.assertTrue(any("llm" in p for p in r.metrics["patterns_detected"]))

    def test_bad_code_lower_efficiency(self):
        good = self.az.analyze(SIMPLE).efficiency_score
        bad  = self.az.analyze(NESTED).efficiency_score
        self.assertLessEqual(bad, good)

    def test_simple_not_critical(self):
        r = self.az.analyze(SIMPLE)
        self.assertNotEqual(r.severity, "critical")

    def test_to_dict_json_serialisable(self):
        import json
        d = self.az.analyze(SIMPLE).to_dict()
        json.dumps(d, default=str)   # must not raise

    def test_batch(self):
        results = self.az.batch_analyze([SIMPLE, NESTED])
        self.assertEqual(len(results), 2)
        for r in results:
            self.assertIsInstance(r, CodeAnalysisResult)

    def test_env_impact_fields(self):
        r = self.az.analyze(SIMPLE)
        env = r.environmental_impact
        for key in ("equivalent_car_miles","equivalent_trees_per_year",
                    "equivalent_flight_hours","equivalent_home_kwh"):
            self.assertIn(key, env)
            self.assertGreaterEqual(env[key], 0)


if __name__ == "__main__":
    unittest.main()
