"""Interactive Flask web app and REST API for Sales Prediction & Budget Optimization."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BEST_MODEL_PATH, MODEL_METADATA_PATH
from src.predict import load_trained_model, optimize_budget_allocation, predict_sales

app = Flask(__name__)


def _get_model_and_meta():
    model = load_trained_model(BEST_MODEL_PATH)
    meta = {}
    if MODEL_METADATA_PATH.exists():
        meta = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    return model, meta


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Sales Prediction &amp; Budget Optimizer — CodeAlpha Task 4</title>
  <style>
    :root {
      --bg: #0f172a; --card: #1e293b; --muted: #94a3b8; --text: #f8fafc;
      --accent: #38bdf8; --green: #34d399; --border: #334155;
    }
    * { box-sizing: border-box; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); padding: 2rem 1rem; }
    .container { max-width: 960px; margin: 0 auto; }
    h1 { margin: 0 0 0.4rem; font-size: 1.8rem; }
    .subtitle { color: var(--muted); margin-bottom: 1.6rem; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 1.25rem; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 1.4rem; }
    .badge { display: inline-block; background: rgba(56,189,248,.15); color: var(--accent); padding: 0.25rem 0.65rem; border-radius: 999px; font-size: 0.85rem; margin-right: 0.5rem; margin-bottom: 0.5rem; }
    label { display: flex; justify-content: space-between; font-weight: 600; margin: 0.9rem 0 0.35rem; font-size: 0.95rem; }
    input[type=number], input[type=range] { width: 100%; }
    input[type=number] { padding: 0.55rem 0.7rem; border-radius: 8px; border: 1px solid var(--border); background: #0f172a; color: var(--text); font-size: 1rem; }
    button { margin-top: 1.1rem; width: 100%; padding: 0.75rem; border: none; border-radius: 8px; background: var(--accent); color: #0f172a; font-weight: 700; font-size: 1rem; cursor: pointer; }
    button:hover { opacity: 0.92; }
    .result-box { margin-top: 1.1rem; padding: 1rem; background: #0f172a; border: 1px solid var(--border); border-radius: 10px; }
    .big-num { font-size: 2.1rem; font-weight: 800; color: var(--green); }
    .small { color: var(--muted); font-size: 0.88rem; }
    .error { color: #f87171; margin-top: 0.6rem; font-size: 0.9rem; }
  </style>
</head>
<body>
  <div class="container">
    <h1>Sales Prediction &amp; Ad Spend Optimizer</h1>
    <p class="subtitle">CodeAlpha Data Science Task 4 — End-to-End Regression Forecasting</p>
    <div>
      <span class="badge">Model: {{ best_name }}</span>
      <span class="badge">Holdout R²: {{ test_r2 }}</span>
      <span class="badge">CV RMSE: {{ cv_rmse }}</span>
      <span class="badge">Holdout MAE: {{ test_mae }}</span>
    </div>

    <div class="grid" style="margin-top: 1.2rem;">
      <div class="card">
        <h2>Predict Future Sales</h2>
        <p class="small">Enter advertising spend per channel (in $ thousands).</p>
        <label>TV Spend ($k) <span id="tvVal">230.1</span></label>
        <input type="range" id="tvRange" min="0" max="300" step="0.5" value="230.1" oninput="sync('tv', this.value)" />
        <input type="number" id="tvInput" min="0" step="0.1" value="230.1" oninput="sync('tv', this.value)" />

        <label>Radio Spend ($k) <span id="radioVal">37.8</span></label>
        <input type="range" id="radioRange" min="0" max="50" step="0.5" value="37.8" oninput="sync('radio', this.value)" />
        <input type="number" id="radioInput" min="0" step="0.1" value="37.8" oninput="sync('radio', this.value)" />

        <label>Newspaper Spend ($k) <span id="newsVal">69.2</span></label>
        <input type="range" id="newsRange" min="0" max="120" step="0.5" value="69.2" oninput="sync('news', this.value)" />
        <input type="number" id="newsInput" min="0" step="0.1" value="69.2" oninput="sync('news', this.value)" />

        <button onclick="runPredict()">Forecast Sales</button>
        <div class="result-box" id="predictResult">
          <div class="small">Predicted Sales</div>
          <div class="big-num" id="predValue">—</div>
          <div class="small" id="predMeta">Click Forecast Sales to compute.</div>
        </div>
        <div class="error" id="predictErr"></div>
      </div>

      <div class="card">
        <h2>Optimize Channel Budget</h2>
        <p class="small">Find the TV / Radio / Newspaper mix that maximizes sales for a total budget.</p>
        <label>Total Ad Budget ($k)</label>
        <input type="number" id="totalBudget" min="5" max="465" step="1" value="200" />
        <button onclick="runOptimize()">Optimize Allocation</button>
        <div class="result-box" id="optResult">
          <div class="small">Max Projected Sales</div>
          <div class="big-num" id="optSales">—</div>
          <div class="small" id="optBreakdown">Enter a budget and click Optimize Allocation.</div>
        </div>
        <div class="error" id="optErr"></div>
      </div>
    </div>
  </div>

  <script>
    function sync(ch, val) {
      document.getElementById(ch + 'Range').value = val;
      document.getElementById(ch + 'Input').value = val;
      document.getElementById(ch + 'Val').textContent = val;
    }
    async function runPredict() {
      document.getElementById('predictErr').textContent = '';
      const tv = parseFloat(document.getElementById('tvInput').value);
      const radio = parseFloat(document.getElementById('radioInput').value);
      const newspaper = parseFloat(document.getElementById('newsInput').value);
      const res = await fetch('/api/predict', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({TV: tv, Radio: radio, Newspaper: newspaper})
      });
      const data = await res.json();
      if (!res.ok) { document.getElementById('predictErr').textContent = data.error || 'Request failed'; return; }
      document.getElementById('predValue').textContent = data.predicted_sales.toFixed(2) + 'k units';
      document.getElementById('predMeta').textContent = 'Total Spend: $' + data.total_spend.toFixed(2) + 'k';
    }
    async function runOptimize() {
      document.getElementById('optErr').textContent = '';
      const budget = parseFloat(document.getElementById('totalBudget').value);
      const res = await fetch('/api/optimize', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({total_budget: budget})
      });
      const data = await res.json();
      if (!res.ok) { document.getElementById('optErr').textContent = data.error || 'Request failed'; return; }
      document.getElementById('optSales').textContent = data.predicted_sales.toFixed(2) + 'k units';
      document.getElementById('optBreakdown').textContent =
        `Recommended Mix → TV: $${data.TV}k | Radio: $${data.Radio}k | Newspaper: $${data.Newspaper}k`;
    }
    runPredict();
  </script>
</body>
</html>
"""


@app.get("/")
def index():
    """Render the interactive prediction dashboard."""
    _, meta = _get_model_and_meta()
    best = meta.get("best_model_summary", {})
    return render_template_string(
        HTML_TEMPLATE,
        best_name=meta.get("best_model_name", "Trained Pipeline"),
        test_r2=f"{best.get('test_r2', 0.0):.4f}",
        cv_rmse=f"{best.get('cv_rmse_mean', 0.0):.4f}",
        test_mae=f"{best.get('test_mae', 0.0):.4f}",
    )


@app.get("/api/health")
def health():
    """Return service and model health status."""
    model_ready = BEST_MODEL_PATH.exists()
    return jsonify({"status": "ok" if model_ready else "model_missing", "model_ready": model_ready})


@app.post("/api/predict")
def api_predict():
    """Predict sales from JSON payload {TV, Radio, Newspaper}."""
    payload = request.get_json(silent=True) or {}
    try:
        tv = float(payload["TV"])
        radio = float(payload["Radio"])
        newspaper = float(payload["Newspaper"])
        model, _ = _get_model_and_meta()
        pred = predict_sales(tv=tv, radio=radio, newspaper=newspaper, model=model)
        return jsonify({
            "TV": tv,
            "Radio": radio,
            "Newspaper": newspaper,
            "total_spend": round(tv + radio + newspaper, 2),
            "predicted_sales": pred,
        })
    except (KeyError, TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.post("/api/optimize")
def api_optimize():
    """Optimize ad channel allocation for a given total_budget."""
    payload = request.get_json(silent=True) or {}
    try:
        total_budget = float(payload["total_budget"])
        model, _ = _get_model_and_meta()
        result = optimize_budget_allocation(total_budget=total_budget, model=model)
        return jsonify(result)
    except (KeyError, TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
