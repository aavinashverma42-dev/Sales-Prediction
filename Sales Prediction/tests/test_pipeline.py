"""Automated tests for data prep, training, inference, and Flask API."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from app.app import app as flask_app
from src.config import BEST_MODEL_PATH, CLEAN_DATA_PATH, MODEL_METADATA_PATH, RAW_DATA_PATH
from src.data_prep import clean_and_validate_data, enrich_for_analysis, load_raw_data
from src.features import AdvertisingFeatureEngineer
from src.predict import optimize_budget_allocation, predict_batch, predict_sales


def test_raw_data_schema_and_count() -> None:
    df = load_raw_data(RAW_DATA_PATH)
    assert len(df) == 200
    assert list(df.columns) == ["TV", "Radio", "Newspaper", "Sales"]
    assert df.isna().sum().sum() == 0


def test_cleaning_removes_invalid_and_duplicates() -> None:
    sample = pd.DataFrame({
        "TV": [100.0, 100.0, -5.0, 50.0],
        "Radio": [20.0, 20.0, 10.0, 15.0],
        "Newspaper": [10.0, 10.0, 5.0, 8.0],
        "Sales": [12.0, 12.0, 6.0, np.nan],
    })
    clean, audit = clean_and_validate_data(sample)
    assert len(clean) == 1
    assert audit["duplicate_rows_removed"] == 1
    assert audit["invalid_rows_removed"] == 1


def test_feature_engineer_stateless_and_shape() -> None:
    df = load_raw_data(RAW_DATA_PATH).head(10)
    eng = AdvertisingFeatureEngineer(include_interactions=True, include_nonlinear=True, include_newspaper=True)
    transformed = eng.fit_transform(df[["TV", "Radio", "Newspaper"]])
    assert transformed.shape == (10, 11)
    assert len(eng.get_feature_names_out()) == 11


def test_trained_model_artifacts_and_accuracy() -> None:
    assert BEST_MODEL_PATH.exists(), "Run main.py to produce trained model artifact."
    assert MODEL_METADATA_PATH.exists()
    assert CLEAN_DATA_PATH.exists()

    meta = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    best = meta["best_model_summary"]
    assert best["test_r2"] >= 0.97, f"Expected high R2 >= 0.97, got {best['test_r2']}"
    assert best["test_rmse"] <= 1.0, f"Expected low RMSE <= 1.0, got {best['test_rmse']}"


def test_prediction_and_validation() -> None:
    pred = predict_sales(tv=230.1, radio=37.8, newspaper=69.2)
    assert 19.0 <= pred <= 25.0

    batch = pd.DataFrame({"TV": [10.0, 250.0], "Radio": [5.0, 40.0], "Newspaper": [10.0, 20.0]})
    preds = predict_batch(batch)
    assert preds.shape == (2,)
    assert preds[1] > preds[0]

    with pytest.raises(ValueError):
        predict_sales(tv=-10.0, radio=10.0, newspaper=5.0)


def test_budget_optimizer_respects_budget() -> None:
    opt = optimize_budget_allocation(total_budget=150.0)
    spent = opt["TV"] + opt["Radio"] + opt["Newspaper"]
    assert abs(spent - 150.0) < 0.1
    assert opt["predicted_sales"] > 0


def test_flask_api_endpoints() -> None:
    client = flask_app.test_client()
    home_resp = client.get("/")
    assert home_resp.status_code == 200
    assert b"Sales Prediction" in home_resp.data

    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    assert health_resp.get_json()["model_ready"] is True

    pred_resp = client.post("/api/predict", json={"TV": 180.0, "Radio": 35.0, "Newspaper": 15.0})
    assert pred_resp.status_code == 200
    assert pred_resp.get_json()["predicted_sales"] > 10.0

    bad_resp = client.post("/api/predict", json={"TV": -5, "Radio": 10, "Newspaper": 10})
    assert bad_resp.status_code == 400

    opt_resp = client.post("/api/optimize", json={"total_budget": 180.0})
    assert opt_resp.status_code == 200
    assert opt_resp.get_json()["predicted_sales"] > 0
