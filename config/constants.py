from enum import Enum

# ─────────────────────────────────────────────────────────────────────────────
# CO2 real-world equivalents
# ─────────────────────────────────────────────────────────────────────────────

CO2_EQUIVALENTS = {
    "tree_planted":         21.77,   # kg CO2 absorbed per tree per year
    "car_driven_mile":       0.411,  # kg CO2 per mile
    "flight_hour":          90.0,    # kg CO2 per flight-hour
    "home_electricity_kwh":  0.92,   # kg CO2 per kWh (US average)
}

# ─────────────────────────────────────────────────────────────────────────────
# Severity levels  — re-calibrated for small scripts
# ─────────────────────────────────────────────────────────────────────────────

class SeverityLevel(Enum):
    EXCELLENT  = "excellent"    # < 0.0005 kg  (sub-gram)
    GOOD       = "good"         # 0.0005 – 0.005 kg
    ACCEPTABLE = "acceptable"   # 0.005  – 0.05  kg
    POOR       = "poor"         # 0.05   – 0.5   kg
    CRITICAL   = "critical"     # >= 0.5 kg

# ─────────────────────────────────────────────────────────────────────────────
# Code patterns — classical + modern carbon-intensive
# ─────────────────────────────────────────────────────────────────────────────

CODE_PATTERNS = {
    # ── Classical ─────────────────────────────────────────────────────────────
    "nested_loops": {
        "multiplier":   3.0,
        "description":  "Nested loops increase computational work quadratically.",
        "optimization": "Use vectorisation (NumPy) or flatten logic.",
    },
    "recursion": {
        "multiplier":   1.8,
        "description":  "Recursive calls increase stack and CPU usage.",
        "optimization": "Use iterative approach or add @lru_cache memoisation.",
    },
    "list_comprehension": {
        "multiplier":   0.6,
        "description":  "Efficient list creation — good practice.",
        "optimization": "Already optimal.",
    },
    "generator": {
        "multiplier":   0.5,
        "description":  "Memory-efficient lazy iteration.",
        "optimization": "Use generators for large datasets.",
    },
    "string_concatenation": {
        "multiplier":   2.0,
        "description":  "String += in loops creates many temporary objects.",
        "optimization": "Use ''.join(list) or an io.StringIO buffer.",
    },
    "regex_operation": {
        "multiplier":   2.5,
        "description":  "Regex is expensive; recompiling in loops is worse.",
        "optimization": "Pre-compile with re.compile() outside loops.",
    },
    "file_io": {
        "multiplier":   3.0,
        "description":  "Disk I/O is energy-expensive.",
        "optimization": "Batch reads; use context managers; cache results.",
    },
    "sleep_operation": {
        "multiplier":   1.2,
        "description":  "sleep() keeps the process alive and wastes resources.",
        "optimization": "Use event-driven / async mechanisms instead.",
    },
    "database_query": {
        "multiplier":   2.0,
        "description":  "Database round-trips are network + I/O heavy.",
        "optimization": "Batch queries; use connection pooling; cache results.",
    },

    # ── Modern carbon-intensive patterns ─────────────────────────────────────
    "llm_api_calls": {
        "multiplier":  10.0,
        "description":  "Each LLM inference call consumes significant GPU energy on remote servers.",
        "optimization": "Cache responses for identical prompts; batch requests.",
    },
    "llm_in_loop": {
        "multiplier":  20.0,
        "description":  "LLM API calls inside a loop multiply energy usage per iteration.",
        "optimization": "Batch all prompts into a single API call; cache results.",
    },
    "gpu_operations": {
        "multiplier":   5.0,
        "description":  "GPU tensor operations have high power draw.",
        "optimization": "Batch operations; use mixed precision (float16); profile with nvidia-smi.",
    },
    "model_training": {
        "multiplier":  15.0,
        "description":  "Training ML models is the most carbon-intensive code operation.",
        "optimization": "Use pre-trained models; fine-tune instead of training from scratch; early stopping.",
    },
    "model_inference": {
        "multiplier":   4.0,
        "description":  "Model inference (predict/generate) uses significant compute.",
        "optimization": "Cache predictions; batch inputs; use quantised/distilled models.",
    },
    "inference_in_loop": {
        "multiplier":  12.0,
        "description":  "Running model inference per loop iteration is very inefficient.",
        "optimization": "Collect all inputs first, then call model.predict(batch) once.",
    },
    "large_data_ops": {
        "multiplier":   3.5,
        "description":  "Loading large datasets (CSV, parquet, numpy arrays) consumes I/O energy.",
        "optimization": "Use chunked reading, lazy loading, or columnar formats (parquet).",
    },
    "cloud_resource_usage": {
        "multiplier":   4.0,
        "description":  "Cloud SDK calls (S3, GCS, Azure) involve network + remote compute.",
        "optimization": "Cache remote data locally; batch SDK calls; choose green regions.",
    },
    "parallel_processing": {
        "multiplier":   2.5,
        "description":  "Spawning many workers multiplies CPU/memory consumption.",
        "optimization": "Cap worker count; prefer async I/O over process pools for I/O-bound work.",
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# Optimisation techniques
# ─────────────────────────────────────────────────────────────────────────────

OPTIMIZATION_TECHNIQUES = {
    "memoization":           {"reduction": 0.70, "description": "Cache function results with @lru_cache.",          "effort": "Low"},
    "vectorization":         {"reduction": 0.40, "description": "Use NumPy/pandas for bulk array operations.",       "effort": "Medium"},
    "lazy_loading":          {"reduction": 0.60, "description": "Load data only when needed (generators, chunks).",  "effort": "Medium"},
    "parallelization":       {"reduction": 0.50, "description": "Use multiprocessing for CPU-bound tasks.",          "effort": "High"},
    "algorithm_improvement": {"reduction": 0.50, "description": "Replace O(n²) with O(n log n) algorithms.",        "effort": "High"},
    "caching":               {"reduction": 0.65, "description": "Cache expensive computations (Redis, lru_cache).",  "effort": "Low"},
    "batch_processing":      {"reduction": 0.55, "description": "Process items in batches instead of one-by-one.",  "effort": "Medium"},
    "async_operations":      {"reduction": 0.55, "description": "Use async/await for I/O-bound operations.",        "effort": "Medium"},
    "model_quantization":    {"reduction": 0.60, "description": "Use INT8/FP16 quantised models for inference.",     "effort": "Medium"},
    "prompt_caching":        {"reduction": 0.80, "description": "Cache LLM responses for identical prompts.",        "effort": "Low"},
    "model_distillation":    {"reduction": 0.70, "description": "Use a smaller distilled model instead of the full one.", "effort": "High"},
}

# ─────────────────────────────────────────────────────────────────────────────
# Misc look-up tables
# ─────────────────────────────────────────────────────────────────────────────

class ImpactCategory(Enum):
    CARBON   = "carbon_footprint"
    ENERGY   = "energy_consumption"
    WATER    = "water_usage"
    EWASTE   = "ewaste_impact"
    RESOURCE = "resource_consumption"

class ResponseCode(Enum):
    SUCCESS        = 200
    CREATED        = 201
    BAD_REQUEST    = 400
    UNAUTHORIZED   = 401
    NOT_FOUND      = 404
    RATE_LIMIT     = 429
    INTERNAL_ERROR = 500

class ModelType(Enum):
    RANDOM_FOREST  = "random_forest"
    XGBOOST        = "xgboost"
    NEURAL_NETWORK = "neural_network"
    GRADIENT_BOOST = "gradient_boost"

LANGUAGE_CONFIG = {
    "python":     {"file_ext": ".py",   "comment": "#",  "complexity": 1.0},
    "java":       {"file_ext": ".java", "comment": "//", "complexity": 1.2},
    "cpp":        {"file_ext": ".cpp",  "comment": "//", "complexity": 1.1},
    "javascript": {"file_ext": ".js",   "comment": "//", "complexity": 1.0},
    "typescript": {"file_ext": ".ts",   "comment": "//", "complexity": 1.1},
    "go":         {"file_ext": ".go",   "comment": "//", "complexity": 0.9},
    "rust":       {"file_ext": ".rs",   "comment": "//", "complexity": 0.85},
}

# Full list of ML features (24 numeric, excluding patterns_detected)
ML_FEATURES = [
    "lines_of_code", "cyclomatic_complexity", "nested_loops_count",
    "function_calls_count", "io_operations_count", "recursion_depth",
    "memory_allocations", "string_operations", "regex_operations",
    "file_operations", "network_operations", "database_queries",
    "loop_iterations_estimated", "conditional_branches", "exception_handlers",
    "imports_count",
    # modern
    "llm_api_calls", "gpu_operations", "model_training_ops",
    "model_inference_calls", "large_data_ops", "cloud_resource_calls",
    "unoptimised_data_load", "parallel_process_count",
]

WATER_USAGE_FACTORS = {
    "coal": 2.5, "natural_gas": 0.5, "nuclear": 0.6,
    "hydro": 100.0, "solar": 0.0, "wind": 0.0, "average": 1.5,
}
EWASTE_FACTORS = {
    "server": 0.05, "personal_computer": 0.02,
    "laptop": 0.01, "mobile": 0.005, "average": 0.02,
}
THRESHOLDS = {
    "carbon_warning":         0.05,
    "energy_warning":         0.10,
    "optimization_potential": 0.30,
}
