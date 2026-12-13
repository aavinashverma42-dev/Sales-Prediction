"""Inference, scenario forecasting, and budget optimization helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.config import BEST_MODEL_PATH, FEATURE_COLUMNS


def load_trained_model(model_path: Path = BEST_MODEL_PATH) -> Any:
    """Load the persisted scikit-learn sales prediction pipeline."""
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {model_path}. Run main.py first.")
    return joblib.load(model_path)


def validate_spend_inputs(tv: float, radio: float, newspaper: float) -> dict[str, float]:
    """Validate advertising spend inputs are finite and non-negative."""
    values = {"TV": tv, "Radio": radio, "Newspaper": newspaper}
    cleaned: dict[str, float] = {}
    for name, val in values.items():
        try:
            fval = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} spend must be numeric, got {val!r}") from exc
        if not np.isfinite(fval) or fval < 0:
            raise ValueError(f"{name} spend must be a finite non-negative number, got {fval}")
        cleaned[name] = fval
    return cleaned


def predict_sales(
    tv: float,
    radio: float,
    newspaper: float,
    model: Any | None = None,
    model_path: Path = BEST_MODEL_PATH,
) -> float:
    """Predict future sales (in thousands of units) from channel spend ($k)."""
    validated = validate_spend_inputs(tv, radio, newspaper)
    loaded_model = model if model is not None else load_trained_model(model_path)
    X = pd.DataFrame([validated], columns=list(FEATURE_COLUMNS))
    pred = float(loaded_model.predict(X)[0])
    return round(max(0.0, pred), 3)


def predict_batch(
    df: pd.DataFrame,
    model: Any | None = None,
    model_path: Path = BEST_MODEL_PATH,
) -> np.ndarray:
    """Predict sales for a DataFrame containing TV, Radio, and Newspaper columns."""
    missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Input DataFrame missing columns: {missing}")
    loaded_model = model if model is not None else load_trained_model(model_path)
    preds = loaded_model.predict(df.loc[:, list(FEATURE_COLUMNS)])
    return np.maximum(0.0, np.asarray(preds, dtype=float))


def optimize_budget_allocation(
    total_budget: float,
    model: Any | None = None,
    model_path: Path = BEST_MODEL_PATH,
    max_tv: float = 300.0,
    max_radio: float = 50.0,
    max_newspaper: float = 115.0,
) -> dict[str, float]:
    """Find the spend allocation across channels maximizing predicted sales within a budget."""
    if not np.isfinite(total_budget) or total_budget <= 0:
        raise ValueError("total_budget must be a positive finite number.")

    loaded_model = model if model is not None else load_trained_model(model_path)
    bounds = [
        (0.0, min(max_tv, float(total_budget))),
        (0.0, min(max_radio, float(total_budget))),
        (0.0, min(max_newspaper, float(total_budget))),
    ]
    cap_sum = sum(b[1] for b in bounds)
    effective_budget = min(float(total_budget), cap_sum)

    def _objective(x: np.ndarray) -> float:
        row = pd.DataFrame([x], columns=list(FEATURE_COLUMNS))
        return -float(loaded_model.predict(row)[0])

    x0 = np.array([0.75 * effective_budget, 0.25 * effective_budget, 0.0], dtype=float)
    x0 = np.clip(x0, [b[0] for b in bounds], [b[1] for b in bounds])
    if np.sum(x0) > 0:
        x0 = x0 * (effective_budget / np.sum(x0))

    res = minimize(
        _objective,
        x0=x0,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "eq", "fun": lambda x: np.sum(x) - effective_budget}],
    )
    alloc = res.x if res.success else x0
    predicted = predict_sales(alloc[0], alloc[1], alloc[2], model=loaded_model)
    return {
        "total_budget": round(effective_budget, 2),
        "TV": round(float(alloc[0]), 2),
        "Radio": round(float(alloc[1]), 2),
        "Newspaper": round(float(alloc[2]), 2),
        "predicted_sales": predicted,
    }
