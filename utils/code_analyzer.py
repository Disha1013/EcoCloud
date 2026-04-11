"""
Code Analyzer — orchestrates feature extraction, ML prediction, and reporting.
Python-only scope. Optimization is Gemini API-powered.
"""

from typing import Dict, List, Any
import hashlib
from dataclasses import dataclass, asdict
from datetime import datetime

from utils.feature_extractor import FeatureExtractor, CodeFeatures
from utils.code_optimizer    import optimize_with_gemini
from models.ml_models        import CarbonFootprintMLModel, HeuristicModel
from config.constants        import (
    SeverityLevel, CODE_PATTERNS, OPTIMIZATION_TECHNIQUES, CO2_EQUIVALENTS
)
from config.settings import config
from utils.logger    import logger


@dataclass
class CodeAnalysisResult:
    """Full result of a code carbon-footprint analysis."""

    code_hash:                str
    timestamp:                str
    language:                 str
    lines_of_code:            int
    metrics:                  Dict[str, Any]
    carbon_footprint:         Dict[str, float]
    severity:                 str
    patterns:                 Dict[str, Any]
    optimization_suggestions: List[Dict[str, Any]]
    efficiency_score:         float
    environmental_impact:     Dict[str, Any]

    def to_dict(self) -> Dict:
        return asdict(self)


class CodeAnalyzer:
    """Main orchestrator: features → carbon prediction → report."""

    def __init__(self, model_type: str = "ml", region: str = "Default"):
        self.model_type       = model_type
        self.region           = region
        self.carbon_intensity = config.CARBON_INTENSITY.get(
            region, config.CARBON_INTENSITY["Default"]
        )

        self.ml_model = CarbonFootprintMLModel() if model_type == "ml" else None
        self.feature_extractor = FeatureExtractor()
        logger.info(f"CodeAnalyzer initialized ({model_type}, {region})")

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    def analyze(self, code: str, language: str = "python") -> CodeAnalysisResult:
        """
        Analyse Python code and return a full CodeAnalysisResult.
        """
        try:
            features        = self.feature_extractor.extract_features(code)
            carbon_result   = self._predict_carbon(features)
            patterns_impact = self.feature_extractor.detect_patterns(features)
            suggestions     = self._generate_suggestions(features, patterns_impact)
            efficiency      = self.feature_extractor.calculate_efficiency_score(features)
            severity        = self._determine_severity(carbon_result["carbon_kg"])
            env_impact      = self._calculate_environmental_impact(carbon_result)

            result = CodeAnalysisResult(
                code_hash                = hashlib.md5(code.encode()).hexdigest(),
                timestamp                = datetime.now().isoformat(),
                language                 = language,
                lines_of_code            = features.lines_of_code,
                metrics                  = features.to_dict(),
                carbon_footprint         = carbon_result,
                severity                 = severity,
                patterns                 = patterns_impact,
                optimization_suggestions = suggestions,
                efficiency_score         = efficiency,
                environmental_impact     = env_impact,
            )

            logger.info(
                f"Analysis done: {features.lines_of_code} LOC, "
                f"{carbon_result['carbon_kg']} kg CO2, severity={severity}"
            )
            return result

        except Exception as exc:
            logger.error(f"Error analysing code: {exc}")
            raise

    def generate_green_code(self, code: str, language: str = "python") -> str:
        """
        Return an optimised version of *code* produced by the Gemini API.
        Only Python is supported; other languages are returned with a note.
        """
        if language.lower() != "python":
            return (
                f"# EcoCloud currently supports Python optimisation only.\n"
                f"# Language '{language}' was passed — returning original code.\n{code}"
            )

        # Pass the detected patterns to Gemini so it can prioritise fixes
        features         = self.feature_extractor.extract_features(code)
        patterns_impact  = self.feature_extractor.detect_patterns(features)
        detected_patterns = list(patterns_impact.keys())

        return optimize_with_gemini(code, detected_patterns)

    def batch_analyze(
        self,
        code_list: List[str],
        languages: List[str] = None,
    ) -> List[CodeAnalysisResult]:
        if languages is None:
            languages = ["python"] * len(code_list)

        results = []
        for code, lang in zip(code_list, languages):
            try:
                results.append(self.analyze(code, lang))
            except Exception as exc:
                logger.error(f"Batch error: {exc}")
        return results

    # ─────────────────────────────────────────────────────────────────────────
    # Carbon prediction
    # ─────────────────────────────────────────────────────────────────────────

    def _predict_carbon(self, features: CodeFeatures) -> Dict[str, float]:
        if self.model_type == "ml" and self.ml_model and self.ml_model.is_trained:
            return self._predict_with_ml(features)
        return self._predict_with_heuristic(features)

    def _predict_with_ml(self, features: CodeFeatures) -> Dict[str, float]:
        fd = features.to_dict()
        fd.pop("patterns_detected", None)
        carbon_kg  = self.ml_model.predict(fd)
        energy_kwh = carbon_kg / self.carbon_intensity
        return {
            "energy_kwh":   round(energy_kwh, 4),
            "carbon_kg":    round(carbon_kg, 4),
            "water_liters": round(energy_kwh * 1.5, 4),
            "ewaste_grams": round(energy_kwh * 0.02, 4),
            "method":       "ml",
        }

    def _predict_with_heuristic(self, features: CodeFeatures) -> Dict[str, float]:
        return HeuristicModel.calculate_carbon_footprint(
            features.to_dict(), self.region
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Severity — re-calibrated for realistic small-code submissions
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _determine_severity(carbon_kg: float) -> str:
        """
        Thresholds re-calibrated so that small scripts (< 50 LOC, no GPU/LLM)
        do not all fall into 'excellent'.  Micro-gram precision retained.

            excellent  : < 0.0005 kg  (< 0.5 g CO2)
            good       : < 0.005  kg  (< 5 g CO2)
            acceptable : < 0.05   kg  (< 50 g CO2)
            poor       : < 0.5    kg  (< 500 g CO2)
            critical   : >= 0.5   kg
        """
        if   carbon_kg < 0.0005:  return SeverityLevel.EXCELLENT.value
        elif carbon_kg < 0.005:   return SeverityLevel.GOOD.value
        elif carbon_kg < 0.05:    return SeverityLevel.ACCEPTABLE.value
        elif carbon_kg < 0.5:     return SeverityLevel.POOR.value
        else:                     return SeverityLevel.CRITICAL.value

    # ─────────────────────────────────────────────────────────────────────────
    # Suggestion generation
    # ─────────────────────────────────────────────────────────────────────────

    def _generate_suggestions(
        self,
        features: CodeFeatures,
        patterns: Dict,
    ) -> List[Dict[str, Any]]:
        suggestions = []
        for pattern_name, pattern_info in patterns.items():
            for opt_name, opt_info in self._opts_for_pattern(pattern_name).items():
                suggestions.append({
                    "pattern":               pattern_name,
                    "issue":                 pattern_info.get("description", ""),
                    "optimization":          opt_name,
                    "solution":              opt_info["description"],
                    "potential_reduction":   f"{opt_info['reduction'] * 100:.0f}%",
                    "implementation_effort": opt_info["effort"],
                    "priority":              self._priority(pattern_name, opt_info["reduction"]),
                })
        suggestions.sort(key=lambda x: x["priority"], reverse=True)
        return suggestions[:10]

    @staticmethod
    def _opts_for_pattern(pattern: str) -> Dict[str, Any]:
        pattern_to_opt = {
            "nested_loops":         ["vectorization", "algorithm_improvement"],
            "recursion":            ["memoization", "algorithm_improvement"],
            "string_concatenation": ["batch_processing"],
            "file_io":              ["lazy_loading", "batch_processing"],
            "regex_operation":      ["caching"],
            "sleep_operation":      ["async_operations"],
            # modern
            "llm_api_calls":        ["caching", "batch_processing"],
            "llm_in_loop":          ["batch_processing", "caching"],
            "gpu_operations":       ["batch_processing", "vectorization"],
            "model_training":       ["algorithm_improvement"],
            "model_inference":      ["caching", "batch_processing"],
            "inference_in_loop":    ["batch_processing"],
            "large_data_ops":       ["lazy_loading", "batch_processing"],
            "cloud_resource_usage": ["caching", "batch_processing"],
        }
        opts = {}
        for opt in pattern_to_opt.get(pattern, ["caching"]):
            if opt in OPTIMIZATION_TECHNIQUES:
                opts[opt] = OPTIMIZATION_TECHNIQUES[opt]
        return opts or {"caching": OPTIMIZATION_TECHNIQUES["caching"]}

    @staticmethod
    def _priority(pattern: str, reduction: float) -> float:
        weights = {
            "llm_in_loop":        20,
            "inference_in_loop":  18,
            "model_training":     15,
            "llm_api_calls":      14,
            "gpu_operations":     12,
            "model_inference":    11,
            "nested_loops":       10,
            "recursion":           8,
            "file_io":             7,
            "regex_operation":     6,
            "string_concatenation":5,
            "sleep_operation":     3,
        }
        return weights.get(pattern, 1) * reduction

    # ─────────────────────────────────────────────────────────────────────────
    # Environmental impact equivalents
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _calculate_environmental_impact(carbon_result: Dict) -> Dict[str, Any]:
        kg = carbon_result["carbon_kg"]
        return {
            "co2_kg":                   kg,
            "equivalent_car_miles":     round(kg / CO2_EQUIVALENTS["car_driven_mile"], 4),
            "equivalent_trees_per_year":round(kg / CO2_EQUIVALENTS["tree_planted"],    4),
            "equivalent_flight_hours":  round(kg / CO2_EQUIVALENTS["flight_hour"],     6),
            "equivalent_home_kwh":      round(kg / CO2_EQUIVALENTS["home_electricity_kwh"], 4),
            "energy_kwh":               carbon_result["energy_kwh"],
            "water_liters":             carbon_result["water_liters"],
            "ewaste_grams":             carbon_result["ewaste_grams"],
        }
