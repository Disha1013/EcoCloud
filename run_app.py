#!/usr/bin/env python3
"""
EcoCloud — unified entry point
===============================

  python run_app.py              # launch Streamlit UI  (default)
  python run_app.py ui           # launch Streamlit UI
  python run_app.py analyze FILE # analyse a Python file in the terminal
  python run_app.py train        # train / retrain all ML models
  python run_app.py evaluate     # evaluate models and produce plots
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from utils.logger import logger


# ── Directory bootstrap ───────────────────────────────────────────────────────

def _setup_dirs() -> None:
    for rel in ["data/raw", "data/processed", "trained_models", "logs", "results"]:
        (ROOT / rel).mkdir(parents=True, exist_ok=True)


# ── Model loader (shared by cli commands) ────────────────────────────────────

def _load_model(analyzer) -> None:
    from config.settings import config
    path = Path(config.MODEL_PATHS["carbon_footprint"])
    if path.exists():
        try:
            analyzer.ml_model.load(path)
            logger.info(f"ML model loaded from {path}")
            return
        except Exception as exc:
            logger.warning(f"Could not load ML model ({exc})")
    logger.warning("No trained model — using heuristic. Run: python run_app.py train")
    analyzer.model_type = "heuristic"


# ── Commands ──────────────────────────────────────────────────────────────────

def cmd_ui(args) -> None:
    """Launch Streamlit frontend."""
    host = getattr(args, "host", "0.0.0.0")
    port = getattr(args, "port", 8501)
    logger.info(f"Starting EcoCloud UI at http://localhost:{port}")
    subprocess.run(
        [
            sys.executable, "-m", "streamlit", "run",
            str(ROOT / "streamlit_app.py"),
            "--server.address", host,
            "--server.port", str(port),
            "--server.headless", "true",
        ],
        check=True,
    )


def cmd_analyze(args) -> None:
    """CLI analysis of a single Python file."""
    from utils.code_analyzer import CodeAnalyzer

    path = Path(args.file)
    if not path.exists():
        logger.error(f"File not found: {path}")
        sys.exit(1)

    code     = path.read_text(encoding="utf-8")
    analyzer = CodeAnalyzer(model_type="ml", region="Default")
    _load_model(analyzer)

    result = analyzer.analyze(code, language="python")
    cf     = result.carbon_footprint
    env    = result.environmental_impact

    print(f"\n{'='*62}")
    print(f"  EcoCloud · {path.name}")
    print(f"{'='*62}")
    print(f"  Lines of code    : {result.lines_of_code}")
    print(f"  Severity         : {result.severity.upper()}")
    print(f"  Efficiency score : {result.efficiency_score:.1f} / 100")
    print(f"  Carbon           : {cf['carbon_kg']} kg CO2")
    print(f"  Energy           : {cf['energy_kwh']} kWh")
    print(f"  Water            : {cf['water_liters']} L")
    print(f"  E-waste          : {cf['ewaste_grams']} g")
    if result.patterns:
        print(f"  Patterns         : {', '.join(result.patterns)}")
    if result.optimization_suggestions:
        s = result.optimization_suggestions[0]
        print(f"\n  Top suggestion   : {s['optimization']}")
        print(f"    Fix            : {s['solution']}")
    print(f"\n  Real-world equivalents:")
    print(f"    {env['equivalent_car_miles']:.5f} car miles")
    print(f"    {env['equivalent_trees_per_year']:.5f} trees / year to offset")
    print(f"{'='*62}\n")

    if getattr(args, "report", False):
        from utils.report_generator import ReportGenerator
        out = ROOT / "results" / f"report_{result.code_hash[:8]}.html"
        ReportGenerator().save_report(result.to_dict(), out, format="html")
        print(f"  HTML report → {out}")


def cmd_train(_args) -> None:
    """Train all ML model backends."""
    import scripts.train_model as tm
    sys.exit(tm.main())


def cmd_evaluate(_args) -> None:
    """Evaluate models and generate evaluation plots."""
    import scripts.evaluate_models as em
    em.main()


# ── Argument parser ───────────────────────────────────────────────────────────

def main() -> None:
    _setup_dirs()

    parser = argparse.ArgumentParser(
        prog="ecocloud",
        description="EcoCloud — Python carbon footprint analyser",
    )
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("ui", help="Launch Streamlit UI (default)")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8501)

    p = sub.add_parser("analyze", help="Analyse a .py file in the terminal")
    p.add_argument("file", help="Path to Python file")
    p.add_argument("--report", action="store_true", help="Also save an HTML report")

    sub.add_parser("train",    help="Train / retrain ML models")
    sub.add_parser("evaluate", help="Evaluate models and generate plots")

    args = parser.parse_args()

    {
        "ui":       cmd_ui,
        "analyze":  cmd_analyze,
        "train":    cmd_train,
        "evaluate": cmd_evaluate,
        None:       cmd_ui,
    }[args.command](args)


if __name__ == "__main__":
    main()
