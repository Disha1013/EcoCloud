"""
Feature Extractor — Python-only, extended for modern carbon-intensive patterns.

New features added beyond the original 17:
  - llm_api_calls          : calls to openai / anthropic / google / huggingface inference APIs
  - gpu_operations         : torch.cuda / tf.device('GPU') / cupy usage
  - model_training_ops     : model.fit / trainer.train / torch optimiser .step()
  - model_inference_calls  : model.predict / model.generate / pipeline()
  - large_data_ops         : pandas read_csv/json with large frames, np.load large arrays
  - cloud_resource_calls   : boto3 / google.cloud / azure SDK calls
  - unoptimised_data_load  : loading full dataset when only a slice is needed
  - parallel_process_count : number of multiprocessing / concurrent.futures workers
"""

import ast
import re
from typing import Dict, List, Any
from dataclasses import dataclass
from config.constants import CODE_PATTERNS, LANGUAGE_CONFIG


@dataclass
class CodeFeatures:
    """Data class for code features — extended with modern carbon-intensive signals."""

    # ── Original features ──────────────────────────────────────────────────────
    lines_of_code:            int
    cyclomatic_complexity:    int
    nested_loops_count:       int
    function_calls_count:     int
    io_operations_count:      int
    recursion_depth:          int
    memory_allocations:       int
    string_operations:        int
    regex_operations:         int
    file_operations:          int
    network_operations:       int
    database_queries:         int
    loop_iterations_estimated: int
    conditional_branches:     int
    exception_handlers:       int
    imports_count:            int

    # ── Modern carbon-intensive features ──────────────────────────────────────
    llm_api_calls:            int   # calls to LLM inference APIs
    gpu_operations:           int   # GPU/CUDA tensor operations
    model_training_ops:       int   # model.fit / trainer.train
    model_inference_calls:    int   # model.predict / model.generate
    large_data_ops:           int   # bulk data loading operations
    cloud_resource_calls:     int   # cloud SDK calls (boto3, gcloud, azure)
    unoptimised_data_load:    int   # full-dataset loads without filtering
    parallel_process_count:   int   # multiprocessing / concurrent workers

    # ── Pattern list ──────────────────────────────────────────────────────────
    patterns_detected: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "lines_of_code":            self.lines_of_code,
            "cyclomatic_complexity":    self.cyclomatic_complexity,
            "nested_loops_count":       self.nested_loops_count,
            "function_calls_count":     self.function_calls_count,
            "io_operations_count":      self.io_operations_count,
            "recursion_depth":          self.recursion_depth,
            "memory_allocations":       self.memory_allocations,
            "string_operations":        self.string_operations,
            "regex_operations":         self.regex_operations,
            "file_operations":          self.file_operations,
            "network_operations":       self.network_operations,
            "database_queries":         self.database_queries,
            "loop_iterations_estimated": self.loop_iterations_estimated,
            "conditional_branches":     self.conditional_branches,
            "exception_handlers":       self.exception_handlers,
            "imports_count":            self.imports_count,
            # modern
            "llm_api_calls":            self.llm_api_calls,
            "gpu_operations":           self.gpu_operations,
            "model_training_ops":       self.model_training_ops,
            "model_inference_calls":    self.model_inference_calls,
            "large_data_ops":           self.large_data_ops,
            "cloud_resource_calls":     self.cloud_resource_calls,
            "unoptimised_data_load":    self.unoptimised_data_load,
            "parallel_process_count":   self.parallel_process_count,
            "patterns_detected":        self.patterns_detected,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Known LLM / GPU / cloud namespaces for call detection
# ─────────────────────────────────────────────────────────────────────────────

_LLM_MODULES = {
    "openai", "anthropic", "cohere", "mistral", "replicate",
    "huggingface_hub", "litellm", "groq", "together",
}
_LLM_METHOD_CALLS = {
    "chat.completions.create", "messages.create", "generate",
    "complete", "completion", "ChatCompletion.create",
    "Completion.create", "invoke", "predict_proba",
}
_GPU_MODULES  = {"torch", "tensorflow", "tf", "cupy", "jax"}
_GPU_METHODS  = {"cuda", "to_device", "device", "gpu", "CudaDevice"}
_CLOUD_MODULES = {"boto3", "botocore", "google.cloud", "azure", "gcloud"}
_TRAIN_METHODS = {"fit", "train", "train_on_batch", "partial_fit", "fine_tune"}
_INFER_METHODS = {"predict", "generate", "transform", "evaluate", "forward"}
_DATA_LOAD_FUNCS = {"read_csv", "read_json", "read_parquet", "read_excel",
                    "load", "loadtxt", "fromfile", "frombuffer"}


class CodeAnalyzerAST(ast.NodeVisitor):
    """Extended AST visitor that captures both classical and modern carbon signals."""

    def __init__(self):
        # ── Classical ─────────────────────────────────────────────────────────
        self.nested_loops_count       = 0
        self.function_calls_count     = 0
        self.io_operations_count      = 0
        self.recursion_depth          = 0
        self.memory_allocations       = 0
        self.string_operations        = 0
        self.regex_operations         = 0
        self.file_operations          = 0
        self.network_operations       = 0
        self.database_queries         = 0
        self.loop_iterations_estimated = 0
        self.conditional_branches     = 0
        self.exception_handlers       = 0
        self.imports_count            = 0
        self.cyclomatic_complexity    = 1
        self.loop_stack               = []
        self.patterns_detected        = []
        self.function_names           = set()

        # ── Modern carbon ─────────────────────────────────────────────────────
        self.llm_api_calls            = 0
        self.gpu_operations           = 0
        self.model_training_ops       = 0
        self.model_inference_calls    = 0
        self.large_data_ops           = 0
        self.cloud_resource_calls     = 0
        self.unoptimised_data_load    = 0
        self.parallel_process_count   = 0

        # Track imported aliases  {alias: canonical_module}
        self._import_aliases: dict = {}

    # ── Loop visitors ─────────────────────────────────────────────────────────

    def visit_For(self, node):
        self.loop_stack.append("for")
        if len(self.loop_stack) > 1:
            self.nested_loops_count += 1
            self._tag("nested_loops")
        self.cyclomatic_complexity += 1
        self.generic_visit(node)
        self.loop_stack.pop()

    def visit_While(self, node):
        self.loop_stack.append("while")
        if len(self.loop_stack) > 1:
            self.nested_loops_count += 1
            self._tag("nested_loops")
        self.cyclomatic_complexity += 1
        self.generic_visit(node)
        self.loop_stack.pop()

    # ── Control flow ──────────────────────────────────────────────────────────

    def visit_If(self, node):
        self.conditional_branches  += 1
        self.cyclomatic_complexity += 1
        self.generic_visit(node)

    def visit_Try(self, node):
        self.exception_handlers    += len(node.handlers)
        self.cyclomatic_complexity += len(node.handlers)
        self.generic_visit(node)

    # ── Assignments / allocations ─────────────────────────────────────────────

    def visit_Assign(self, node):
        self.memory_allocations += 1
        self.generic_visit(node)

    # ── Imports ───────────────────────────────────────────────────────────────

    def visit_Import(self, node):
        self.imports_count += len(node.names)
        for alias in node.names:
            key = alias.asname or alias.name
            self._import_aliases[key] = alias.name
            self._classify_import(alias.name)
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        module = node.module or ""
        self.imports_count += len(node.names)
        for alias in node.names:
            key = alias.asname or alias.name
            self._import_aliases[key] = f"{module}.{alias.name}"
            self._classify_import(module)
        self.generic_visit(node)

    def _classify_import(self, module_name: str):
        """Tag patterns based on imported module."""
        m = module_name.lower()
        if any(llm in m for llm in _LLM_MODULES):
            self._tag("llm_api_usage")
        if any(gpu in m for gpu in _GPU_MODULES):
            self._tag("gpu_usage")
        if any(cloud in m for cloud in _CLOUD_MODULES):
            self._tag("cloud_resource_usage")

    # ── Function calls ────────────────────────────────────────────────────────

    def visit_Call(self, node):
        self.function_calls_count += 1

        func_name, attr_chain = self._resolve_call(node)

        # ── Classical ops ─────────────────────────────────────────────────────
        if func_name in {"open", "read", "write", "close"}:
            self.file_operations += 1
            self._tag("file_io")
        elif func_name in {"request", "get", "post", "socket", "connect", "urlopen"}:
            self.network_operations += 1
        elif func_name in {"query", "execute", "select", "insert", "update", "cursor"}:
            self.database_queries += 1
            self._tag("database_query")
        elif func_name in {"match", "search", "sub", "compile", "findall", "finditer"}:
            self.regex_operations += 1
            self._tag("regex_operation")
        elif func_name == "sleep":
            self._tag("sleep_operation")

        # ── LLM API calls ─────────────────────────────────────────────────────
        if self._is_llm_call(func_name, attr_chain):
            self.llm_api_calls += 1
            self._tag("llm_api_calls")
            # LLM call inside a loop is especially expensive
            if self.loop_stack:
                self._tag("llm_in_loop")

        # ── GPU ops ───────────────────────────────────────────────────────────
        if self._is_gpu_call(func_name, attr_chain):
            self.gpu_operations += 1
            self._tag("gpu_operations")

        # ── Model training ────────────────────────────────────────────────────
        if func_name in _TRAIN_METHODS or any(t in attr_chain for t in _TRAIN_METHODS):
            self.model_training_ops += 1
            self._tag("model_training")

        # ── Model inference ───────────────────────────────────────────────────
        if func_name in _INFER_METHODS or any(i in attr_chain for i in _INFER_METHODS):
            self.model_inference_calls += 1
            self._tag("model_inference")
            if self.loop_stack:
                self._tag("inference_in_loop")

        # ── Large data loading ────────────────────────────────────────────────
        if func_name in _DATA_LOAD_FUNCS:
            self.large_data_ops += 1
            self._tag("large_data_ops")

        # ── Cloud SDK calls ───────────────────────────────────────────────────
        if self._is_cloud_call(func_name, attr_chain):
            self.cloud_resource_calls += 1
            self._tag("cloud_resource_usage")

        # ── Parallel workers ──────────────────────────────────────────────────
        if func_name in {"Pool", "ProcessPoolExecutor", "ThreadPoolExecutor",
                         "Process", "Thread", "Parallel"}:
            self.parallel_process_count += 1
            self._tag("parallel_processing")

        self.generic_visit(node)

    # ── Efficient patterns ────────────────────────────────────────────────────

    def visit_ListComp(self, node):
        self._tag("list_comprehension")
        self.generic_visit(node)

    def visit_GeneratorExp(self, node):
        self._tag("generator")
        self.generic_visit(node)

    # ── String concatenation ──────────────────────────────────────────────────

    def visit_BinOp(self, node):
        if isinstance(node.op, ast.Add) and self._is_string_op(node):
            self.string_operations += 1
            self._tag("string_concatenation")
        self.generic_visit(node)

    # ── Recursion detection ───────────────────────────────────────────────────

    def visit_FunctionDef(self, node):
        self.function_names.add(node.name)
        if self._has_recursion(node):
            self.recursion_depth += 1
            self._tag("recursion")
        self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef  # handle async defs too

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _tag(self, pattern: str):
        if pattern not in self.patterns_detected:
            self.patterns_detected.append(pattern)

    @staticmethod
    def _resolve_call(node) -> tuple[str, list[str]]:
        """Return (leaf_name, [attr, chain, ...]) for a Call node."""
        func = node.func
        if isinstance(func, ast.Name):
            return func.id, []
        if isinstance(func, ast.Attribute):
            chain = []
            cur   = func
            while isinstance(cur, ast.Attribute):
                chain.append(cur.attr)
                cur = cur.value
            if isinstance(cur, ast.Name):
                chain.append(cur.id)
            chain.reverse()
            return func.attr, chain
        return "", []

    def _is_llm_call(self, func_name: str, chain: list[str]) -> bool:
        chain_str = ".".join(chain).lower()
        if any(llm in chain_str for llm in _LLM_MODULES):
            return True
        if func_name.lower() in {"create", "complete", "chat", "generate", "invoke"}:
            if any(llm in chain_str for llm in _LLM_MODULES):
                return True
        # pipeline() from transformers
        if func_name == "pipeline":
            return True
        return False

    def _is_gpu_call(self, func_name: str, chain: list[str]) -> bool:
        chain_str = ".".join(chain).lower()
        if "cuda" in chain_str or "gpu" in chain_str:
            return True
        if any(g in chain_str for g in _GPU_MODULES):
            if func_name in {"tensor", "Tensor", "zeros", "ones", "randn",
                             "matmul", "conv2d", "backward", "step"}:
                return True
        return False

    def _is_cloud_call(self, func_name: str, chain: list[str]) -> bool:
        chain_str = ".".join(chain).lower()
        return any(c in chain_str for c in _CLOUD_MODULES)

    def _has_recursion(self, node) -> bool:
        name = node.name
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                if isinstance(child.func, ast.Name) and child.func.id == name:
                    return True
        return False

    @staticmethod
    def _is_string_op(node) -> bool:
        def _is_str(n):
            return isinstance(n, ast.Constant) and isinstance(n.value, str)
        return _is_str(node.left) or _is_str(node.right)


# ─────────────────────────────────────────────────────────────────────────────
# FeatureExtractor
# ─────────────────────────────────────────────────────────────────────────────

class FeatureExtractor:
    """Extract features from Python source code."""

    def __init__(self):
        self.patterns = CODE_PATTERNS

    def extract_features(self, code: str) -> CodeFeatures:
        lines_of_code = len([l for l in code.split("\n") if l.strip()])

        try:
            tree     = ast.parse(code)
            analyzer = CodeAnalyzerAST()
            analyzer.visit(tree)
        except SyntaxError:
            analyzer = CodeAnalyzerAST()
            self._regex_fallback(code, analyzer)

        loop_iters = self._estimate_loop_iterations(code)

        return CodeFeatures(
            lines_of_code            = lines_of_code,
            cyclomatic_complexity    = analyzer.cyclomatic_complexity,
            nested_loops_count       = analyzer.nested_loops_count,
            function_calls_count     = analyzer.function_calls_count,
            io_operations_count      = analyzer.file_operations,
            recursion_depth          = analyzer.recursion_depth,
            memory_allocations       = analyzer.memory_allocations,
            string_operations        = analyzer.string_operations,
            regex_operations         = analyzer.regex_operations,
            file_operations          = analyzer.file_operations,
            network_operations       = analyzer.network_operations,
            database_queries         = analyzer.database_queries,
            loop_iterations_estimated= loop_iters,
            conditional_branches     = analyzer.conditional_branches,
            exception_handlers       = analyzer.exception_handlers,
            imports_count            = analyzer.imports_count,
            # modern
            llm_api_calls            = analyzer.llm_api_calls,
            gpu_operations           = analyzer.gpu_operations,
            model_training_ops       = analyzer.model_training_ops,
            model_inference_calls    = analyzer.model_inference_calls,
            large_data_ops           = analyzer.large_data_ops,
            cloud_resource_calls     = analyzer.cloud_resource_calls,
            unoptimised_data_load    = analyzer.unoptimised_data_load,
            parallel_process_count   = analyzer.parallel_process_count,
            patterns_detected        = analyzer.patterns_detected,
        )

    # ── Fallback ──────────────────────────────────────────────────────────────

    def _regex_fallback(self, code: str, analyzer: CodeAnalyzerAST):
        analyzer.nested_loops_count   = len(re.findall(r"for.*for|while.*while", code))
        analyzer.function_calls_count = len(re.findall(r"\w+\(", code))
        analyzer.imports_count        = len(re.findall(r"^import |^from ", code, re.MULTILINE))
        # Modern patterns via regex
        analyzer.llm_api_calls     = len(re.findall(
            r"(openai|anthropic|cohere|mistral|pipeline)\s*\.", code, re.I))
        analyzer.gpu_operations    = len(re.findall(r"\.(cuda|gpu|to_device)\(", code, re.I))
        analyzer.model_training_ops= len(re.findall(r"\.(fit|train)\(", code))

    # ── Loop iteration estimation ─────────────────────────────────────────────

    def _estimate_loop_iterations(self, code: str) -> int:
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return 0
        total = 0
        for node in ast.walk(tree):
            if isinstance(node, (ast.For, ast.While)):
                total += 10
        return total

    # ── Pattern detection (for suggestions) ──────────────────────────────────

    def detect_patterns(self, features: CodeFeatures) -> Dict[str, Any]:
        patterns_impact = {}
        for pattern in features.patterns_detected:
            if pattern in self.patterns:
                patterns_impact[pattern] = self.patterns[pattern]
        return patterns_impact

    # ── Efficiency score ──────────────────────────────────────────────────────

    def calculate_efficiency_score(self, features: CodeFeatures) -> float:
        score = 100.0

        # Classical penalties
        penalties = {
            "nested_loops":        20,
            "recursion":           15,
            "string_concatenation": 10,
            "regex_operation":     10,
            "sleep_operation":      5,
            "file_io":              8,
            "database_query":       8,
        }
        # Modern high-impact penalties
        modern_penalties = {
            "llm_api_calls":       30,   # very carbon-intensive
            "llm_in_loop":         40,   # catastrophically expensive
            "gpu_operations":      15,
            "model_training":      25,
            "model_inference":     15,
            "inference_in_loop":   35,
            "large_data_ops":      10,
            "cloud_resource_usage": 8,
        }

        for pat, penalty in {**penalties, **modern_penalties}.items():
            if pat in features.patterns_detected:
                score -= penalty

        # Rewards
        if "list_comprehension" in features.patterns_detected:
            score += 10
        if "generator" in features.patterns_detected:
            score += 10

        # Complexity penalty
        score -= features.cyclomatic_complexity * 2

        return max(0.0, min(100.0, score))
