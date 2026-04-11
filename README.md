# 🌱 EcoCloud — Python Carbon Footprint Analyser

EcoCloud analyses Python code for its environmental impact — estimating energy consumption, CO₂ emissions, water usage, and e-waste — and then uses **Gemini AI** to produce a greener rewrite. The entire user interface runs on **Streamlit**; no web server or Docker setup is needed.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Project Flow & Architecture](#project-flow--architecture)
3. [File Structure](#file-structure)
4. [Setup & Installation](#setup--installation)
5. [Adding Your Google API Key](#adding-your-google-api-key)
6. [Training the ML Models](#training-the-ml-models)
7. [Evaluating the Models](#evaluating-the-models)
8. [Choosing the Best Model](#choosing-the-best-model)
9. [Checking the Optimization Workflow](#checking-the-optimization-workflow)
10. [Running the Application](#running-the-application)
11. [Running Tests](#running-tests)

---

## Project Overview

EcoCloud is a sustainable-software tool that:

- **Extracts 24 code features** from Python source via AST (Abstract Syntax Tree) analysis — including classical signals (loops, recursion, I/O) and modern carbon-intensive ones (LLM API calls, GPU ops, model training).
- **Predicts carbon footprint** using a trained Gradient Boosting / Random Forest model (or falls back to a rule-based heuristic when no model is available).
- **Classifies severity** on a five-level scale: Excellent → Good → Acceptable → Poor → Critical.
- **Generates optimisation suggestions** ranked by impact.
- **Rewrites the code** using the Gemini API to minimise energy consumption while preserving behaviour.

---

## Project Flow & Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    USER (Streamlit UI)                      │
│           Paste code  /  Upload .py file                    │
└────────────────────────────┬────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────┐
│              Feature Extraction  (utils/feature_extractor.py)│
│                                                             │
│  Python AST walker → 24 numeric features                   │
│  e.g. nested_loops, llm_api_calls, gpu_operations …        │
└────────────────────────────┬────────────────────────────────┘
                             │
               ┌─────────────┴──────────────┐
               │                            │
               ▼                            ▼
┌──────────────────────┐      ┌─────────────────────────────┐
│  ML Model            │      │  Heuristic Model            │
│  (models/ml_models.py│      │  (rule-based fallback)      │
│  trained on 1 000-   │      │  used when no .pkl exists   │
│  row energy dataset) │      └──────────────┬──────────────┘
└──────────┬───────────┘                     │
           └──────────────┬──────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│            Carbon Footprint Result                          │
│   energy_kwh  │  carbon_kg  │  water_liters  │  ewaste_g   │
│   severity    │  efficiency_score  │  patterns               │
│   optimization_suggestions  │  real-world equivalents       │
└────────────────────────────┬────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────┐
│             AI API  (utils/code_optimizer.py)               │
│   Sends code + detected patterns → green rewrite            │
│   Returns optimised Python (or original if API unavailable) │
└────────────────────────────┬────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────┐
│           Streamlit UI  (streamlit_app.py)                  │
│   Metrics cards  │  Severity badge  │  Efficiency bar       │
│   Pattern pills  │  Suggestions     │  Optimised code       │
│   Download button for optimised .py                         │
└─────────────────────────────────────────────────────────────┘
```

### Training / Evaluation Flow (one-time, offline)

```
data/raw/energy_metrics.csv
        │
        ▼
scripts/train_model.py
  ├─ Trains: random_forest, gradient_boost, extra_trees, mlp
  ├─ Picks best model by RMSE on held-out test split
  └─ Saves → trained_models/carbon_footprint_model.pkl
             trained_models/carbon_*.pkl  (per-backend)
             trained_models/training_results.json

scripts/evaluate_models.py
  ├─ Loads each saved .pkl
  ├─ Runs metrics (RMSE, MAE, R²) on test split
  └─ Saves plots → trained_models/evaluation/
       comparison_bar.png
       actual_vs_predicted.png
       residuals.png
       feature_importance.png
       learning_curve.png
```

---

## File Structure

```
EcoCloud/
├── streamlit_app.py          ← Main Streamlit UI (entry point)
├── run_app.py                ← CLI helper (train / evaluate / analyze / ui)
├── requirements.txt
├── config.example.env        ← Copy to .env and add your API key
│
├── config/
│   ├── settings.py           ← App config (paths, carbon intensity, API key)
│   └── constants.py          ← Severity levels, code patterns, ML features
│
├── models/
│   └── ml_models.py          ← CarbonFootprintMLModel + HeuristicModel
│
├── utils/
│   ├── code_analyzer.py      ← Orchestrator: features → prediction → result
│   ├── code_optimizer.py     ← Calls  Gemini API for green rewrite
│   ├── feature_extractor.py  ← AST-based 24-feature extractor
│   ├── report_generator.py   ← HTML / JSON / text report output
│   └── logger.py             ← Logging setup
│
├── scripts/
│   ├── train_model.py        ← Train all backends, pick best, save .pkl
│   └── evaluate_models.py    ← Evaluation metrics + plot generation
│
├── data/
│   └── raw/
│       ├── energy_metrics.csv    ← 1 000-row training dataset
│       ├── carbon_data.csv
│       └── code_samples.csv
│
├── trained_models/           ← Auto-created; holds .pkl files after training
│   └── evaluation/           ← Auto-created; holds evaluation plots
│
├── tests/
│   ├── test_models.py        ← Unit tests for ML models
│   └── test_analyzer.py      ← Unit tests for code analyser
│
└── results/                  ← Auto-created; holds generated reports
```

---

## Setup & Installation

### Prerequisites

- Python 3.9 or higher
- pip

### Steps

```bash
# 1. Clone / unzip the project
cd EcoCloud

# 2. (Recommended) Create a virtual environment
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Adding Your Google API Key

The **Gemini AI green-rewrite** feature requires an Google API key. Analysis and ML prediction work without it.

### Step 1 — Get your key

Visit [https://console.google.com/](https://console.google.com/), sign in, and create an API key.

### Step 2 — Create your `.env` file

```bash
cp config.example.env .env
```

Open `.env` in any text editor and replace the placeholder:

```env
GOOGLE_API_KEY=sk-ant-YOUR_REAL_KEY_HERE
```

### Step 3 — Verify the key is loaded

When you run the app, the optimizer logs:

```
INFO  Sending N chars of Python code to AI for optimisation...
INFO  AI optimisation successful.
```

If the key is missing you will see a warning in the Streamlit UI and the original code is returned unchanged — all other features still work normally.

---

## Training the ML Models

Train all four model backends (Random Forest, Gradient Boosting, Extra Trees, MLP neural net) and automatically save the best one:

```bash
# Full training — all 4 backends
python run_app.py train

# Quick training — Random Forest only (faster, good default)
python scripts/train_model.py --quick
```

**What happens:**

1. Loads `data/raw/energy_metrics.csv` (1 000 rows, 24 features + `carbon_kg` target).
2. Trains each backend with cross-validation.
3. Compares RMSE scores.
4. Saves each backend as `trained_models/carbon_<name>.pkl`.
5. Copies the **best** backend to `trained_models/carbon_footprint_model.pkl` (this is what the app loads).
6. Writes a summary to `trained_models/training_results.json`.

**Training output example:**

```
Training: random_forest   RMSE=0.000812  MAE=0.000403  R²=0.9741
Training: gradient_boost  RMSE=0.000744  MAE=0.000371  R²=0.9803
Training: extra_trees     RMSE=0.000889  MAE=0.000441  R²=0.9698
Training: mlp             RMSE=0.001120  MAE=0.000590  R²=0.9501
Best model: gradient_boost  →  saved to trained_models/carbon_footprint_model.pkl
```

> **Note:** If no trained model is found at startup, the app falls back to the built-in rule-based heuristic automatically.

---

## Evaluating the Models

After training, generate evaluation plots and metrics:

```bash
python run_app.py evaluate
# or directly:
python scripts/evaluate_models.py
```

Plots are saved to `trained_models/evaluation/`:

| File | What it shows |
|------|---------------|
| `comparison_bar.png` | RMSE / MAE / R² for all 4 backends side by side |
| `actual_vs_predicted.png` | Scatter plot of ground truth vs model predictions |
| `residuals.png` | Residual distribution (ideal = centred at 0) |
| `feature_importance.png` | Top-15 most influential features |
| `learning_curve.png` | How RMSE changes with training set size |
| `extrapolation.png` | Predicted carbon vs lines-of-code for tiny scripts |

---

## Choosing the Best Model

The training script selects the best model automatically (lowest RMSE on the held-out 20 % test split). To inspect or override manually:

```bash
# View the training summary
cat trained_models/training_results.json
```

The JSON lists RMSE, MAE, and R² for every backend trained. To manually use a specific backend, copy it:

```bash
# Example: force the extra_trees model as the default
cp trained_models/carbon_extra_trees.pkl trained_models/carbon_footprint_model.pkl
```

**Model comparison guide:**

| Backend | Strengths | When to prefer |
|---------|-----------|----------------|
| `gradient_boost` | Lowest variance, smooth predictions | General use (usually best) |
| `random_forest` | Good extrapolation, robust to outliers | Diverse code types |
| `extra_trees` | Fastest training and inference | When speed matters |
| `mlp` | Non-linear patterns, complex relationships | Large datasets (500 + rows) |

---

## Checking the Optimization Workflow

To verify the AI-powered rewrite end-to-end from the command line:

```bash
# Analyse any Python file and print results to the terminal
python run_app.py analyze path/to/your_script.py

# Analyse and also save an HTML report to results/
python run_app.py analyze path/to/your_script.py --report
```

**What the workflow does:**

1. Reads the `.py` file.
2. Runs the 24-feature extractor.
3. Predicts carbon footprint with the ML model (or heuristic).
4. Sends code + detected patterns to Gemini API.
5. Prints results to the terminal; saves HTML report if `--report` is passed.

**To test the optimizer in isolation (Python REPL):**

```python
from utils.code_optimizer import optimize_with_google

code = """
def fib(n):
    if n <= 1: return n
    return fib(n-1) + fib(n-2)
"""

optimized = optimize_with_google(code, detected_patterns=["recursion"])
print(optimized)
```

If the API key is not set, you will get the original code back with a `# WARNING:` comment prepended.

---

## Running the Application

### Option A — via the helper script (recommended)

```bash
python run_app.py
# or explicitly:
python run_app.py ui
```

### Option B — directly via Streamlit

```bash
streamlit run streamlit_app.py
```

### Option C — custom host/port

```bash
python run_app.py ui --host 127.0.0.1 --port 8502
```

Open your browser at **http://localhost:8501** (default).

### Using the UI

1. **Select Region** — affects carbon intensity (kg CO₂ / kWh). India is the default.
2. **Upload a `.py` file** or **paste Python code** in the text area.
3. Click **Run analysis**.
4. View the results panel:
   - Severity badge (Excellent → Critical)
   - 4-up metric cards: Energy, CO₂, Water, E-Waste
   - Efficiency score bar
   - Detected pattern pills (high-impact ones highlighted in red)
   - Real-world equivalents (car miles, trees, flight hours)
   - Expandable **Code metrics** table (all 24 features)
   - Expandable **Optimisation suggestions** (ranked by potential reduction)
   - Expandable **AI-optimised Python code** with download button
5. Click **Reset** to clear and start over.

---

## Running Tests

```bash
# Run all tests
pytest tests/

# Run with coverage report
pytest tests/ --cov=. --cov-report=term-missing

# Run a specific test file
pytest tests/test_models.py
pytest tests/test_analyzer.py
```

---

## Environment Variables Reference

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `GOOGLE_API_KEY` | For AI rewrite | _(none)_ | Google GEMINI API key |
| `ECOCLOUD_ENV` | No | `development` | `development` or `production` |
| `STREAMLIT_PORT` | No | `8501` | Port for the Streamlit server |
| `LOG_LEVEL` | No | `INFO` | `DEBUG`, `INFO`, `WARNING`, or `ERROR` |

---

## Troubleshooting

**"No trained model found — using heuristic"**
Run `python run_app.py train` first. The heuristic still produces reasonable results.

**Gemini optimisation returns original code with a WARNING comment**
Your `GOOGLE_API_KEY` is missing or invalid. Check your `.env` file.

**`ModuleNotFoundError` on import**
Make sure your virtual environment is active and `pip install -r requirements.txt` completed without errors.

**Streamlit not found**
Run `pip install streamlit` or reinstall requirements.

---

*EcoCloud 2026 · Sustainable computing for Python workflows*
