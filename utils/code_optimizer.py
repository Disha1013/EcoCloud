"""
Code Optimizer Module — Google Gemini API Powered
Sends code to the Google Gemini API with a targeted prompt and returns
an optimized version. Python-only (as per project scope).
"""

import os
from google import genai
from typing import Optional
from utils.logger import logger


GEMINI_MODEL = "gemini-2.5-flash"

# ─────────────────────────────────────────────
# System + user prompt templates
# ─────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert Python engineer specialising in green-software engineering
and sustainable computing. Your sole task is to rewrite Python code so that it:
  1. Reduces CPU / memory / I-O / GPU / network work as much as possible.
  2. Avoids carbon-intensive operations (LLM API calls in tight loops, redundant
     model inference, un-batched GPU work, repeated file reads, inefficient
     data structures, etc.).
  3. Remains semantically equivalent — the optimised code must do the same thing
     as the original.
  4. Is clean, readable, and well-commented where a change needs explanation.

Rules you MUST follow:
  - Return ONLY the optimised Python code. No prose, no markdown fences, no
    preamble. Just raw Python.
  - If you add a comment to explain an optimisation, keep it concise (one line).
  - Do NOT change function / class / variable names.
  - Do NOT add new external dependencies unless they are from the Python
    standard library or numpy/pandas (already common).
  - If the code is already optimal, return it unchanged."""

USER_PROMPT_TEMPLATE = """Optimise the following Python code for minimum carbon footprint.
Focus especially on:
  - Eliminating redundant LLM / API calls
  - Batching GPU / model-inference work
  - Replacing nested loops with vectorised operations
  - Caching expensive computations (memoisation, lru_cache)
  - Using generators / lazy evaluation instead of eager list construction
  - Minimising file / network I-O inside loops
  - Pre-compiling regex patterns
  - Using efficient data structures (sets for membership tests, deque for queues)

Detected inefficient patterns in this code: {patterns}

CODE TO OPTIMISE:
{code}"""


def _get_api_key() -> Optional[str]:
    """Read the Gemini API key from environment or config."""
    # return (
        # os.environ.get("GEMINI_API_KEY")
        # or os.environ.get("GOOGLE_API_KEY")
    # )
    return "AIzaSyAzyHkCHrEpGCPVGHOG2c2rGRnA1eUv1L0"


def optimize_with_gemini(code: str, detected_patterns=None) -> str:
    """
    Send Python code to Gemini and return an optimised version.

    Args:
        code:               Original Python source code.
        detected_patterns:  List of pattern names detected by FeatureExtractor
                            (e.g. ['nested_loops', 'llm_api_calls']).

    Returns:
        Optimised Python source code string.
        Falls back to the original code if the API call fails.
    """
    api_key = _get_api_key()
    if not api_key:
        logger.warning(
            "GEMINI_API_KEY not set — returning original code without optimisation."
        )
        return _fallback_comment(code, "GEMINI_API_KEY environment variable not set.")

    patterns_str = ", ".join(detected_patterns) if detected_patterns else "none detected"
    user_message = USER_PROMPT_TEMPLATE.format(
        patterns=patterns_str,
        code=code,
    )

    # Combine system prompt and user message (Gemini handles them as one prompt)
    full_prompt = f"{SYSTEM_PROMPT}\n\n{user_message}"

    try:
        logger.info(f"Sending {len(code)} chars of Python code to Gemini for optimisation...")

        # Initialise the Gemini client and call the API
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(model=GEMINI_MODEL, contents=full_prompt)

        # Extract the optimised code from the response
        optimised = response.text.strip()

        # Strip accidental markdown code fences that Gemini might add
        if optimised.startswith("```"):
            lines = optimised.splitlines()
            if lines[-1].strip() == "```":
                lines = lines[1:-1]
            else:
                lines = lines[1:]
            optimised = "\n".join(lines).strip()

        logger.info("Gemini optimisation successful.")
        return optimised

    except Exception as exc:
        error_msg = str(exc)

        if "timeout" in error_msg.lower():
            logger.error("Gemini API request timed out.")
            return _fallback_comment(code, "Optimisation timed out — original code returned.")
        elif "quota" in error_msg.lower() or "429" in error_msg:
            logger.error("Gemini API quota exceeded.")
            return _fallback_comment(code, "API quota exceeded — original code returned.")
        elif "api_key" in error_msg.lower() or "401" in error_msg or "403" in error_msg:
            logger.error(f"Gemini API authentication error: {exc}")
            return _fallback_comment(code, "Invalid API key — original code returned.")
        elif "404" in error_msg:
            logger.error(f"Gemini model not found: {exc}")
            return _fallback_comment(code, "Gemini model not found — original code returned.")
        else:
            logger.error(f"Unexpected error during Gemini optimisation: {exc}")
            return _fallback_comment(code, f"Optimisation failed ({exc}) — original code returned.")


def _fallback_comment(code: str, reason: str) -> str:
    """Prepend a warning comment to the original code when optimisation fails."""
    return f"# WARNING: {reason}\n{code}"

if __name__ == "__main__":
    # Example usage
    with open("scripts/py_script_for_test.py", "r", encoding="utf-8") as f:
        sample_code = f.read()
    opt_code = optimize_with_gemini(sample_code)
    print(opt_code)