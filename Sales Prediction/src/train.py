"""Model training, hyperparameter tuning, cross-validation, and selection."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
)
from sklearn.linear_model import ElasticNet, HuberRegressor, LinearRegression, Ridge
from sklearn.metrics import (
    explained_variance_score,
    make_scorer,
    mean_absolute_error,
    mean_absolute_percentage_error,
    root_mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV, KFold, RepeatedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR

from src.config import (
    BEST_MODEL_PATH,
    CV_N_REPEATS,
    CV_N_SPLITS,
    FEATURE_COLUMNS,
    MODEL_METADATA_PATH,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.features import AdvertisingFeatureEngineer


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute standard regression evaluation metrics."""
    residuals = y_true - y_pred
    return {
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 5),
        "mape_pct": round(float(mean_absolute_percentage_error(y_true, y_pred) * 100.0), 3),
        "max_error": round(float(np.max(np.abs(residuals))), 4),
        "explained_variance": round(float(explained_variance_score(y_true, y_pred)), 5),
    }


def split_dataset(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a stratified-by-quantile train/test split for balanced sales coverage."""
    X = df.loc[:, list(FEATURE_COLUMNS)].copy()
    y = df[TARGET_COLUMN].copy()
    y_bins = pd.qcut(y, q=5, labels=False, duplicates="drop")
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y_bins)


def _build_candidate_specs() -> list[dict[str, Any]]:
    """Define baseline and tuned candidate model specifications."""
    return [
        {
            "name": "Dummy_Mean_Baseline",
            "estimator": DummyRegressor(strategy="mean"),
            "param_grid": None,
        },
        {
            "name": "OLS_Linear_Baseline",
            "estimator": Pipeline([
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]),
            "param_grid": None,
        },
        {
            "name": "Domain_Ridge",
            "estimator": Pipeline([
                ("features", AdvertisingFeatureEngineer()),
                ("scaler", StandardScaler()),
                ("model", Ridge(random_state=RANDOM_STATE)),
            ]),
            "param_grid": {
                "features__include_interactions": [True],
                "features__include_nonlinear": [True],
                "features__include_newspaper": [True, False],
                "model__alpha": [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
            },
        },
        {
            "name": "Domain_ElasticNet",
            "estimator": Pipeline([
                ("features", AdvertisingFeatureEngineer()),
                ("scaler", StandardScaler()),
                ("model", ElasticNet(max_iter=20000, random_state=RANDOM_STATE)),
            ]),
            "param_grid": {
                "features__include_newspaper": [True, False],
                "model__alpha": [0.001, 0.005, 0.01, 0.05, 0.1],
                "model__l1_ratio": [0.1, 0.5, 0.9, 1.0],
            },
        },
        {
            "name": "Domain_Huber",
            "estimator": Pipeline([
                ("features", AdvertisingFeatureEngineer()),
                ("scaler", StandardScaler()),
                ("model", HuberRegressor(max_iter=5000)),
            ]),
            "param_grid": {
                "features__include_newspaper": [True, False],
                "model__epsilon": [1.2, 1.35, 1.5, 1.75],
                "model__alpha": [0.001, 0.01, 0.1, 1.0],
            },
        },
        {
            "name": "Polynomial_Ridge",
            "estimator": Pipeline([
                ("poly", PolynomialFeatures(include_bias=False)),
                ("scaler", StandardScaler()),
                ("model", Ridge(random_state=RANDOM_STATE)),
            ]),
            "param_grid": {
                "poly__degree": [2, 3],
                "model__alpha": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0],
            },
        },
        {
            "name": "SVR_RBF",
            "estimator": Pipeline([
                ("features", AdvertisingFeatureEngineer()),
                ("scaler", StandardScaler()),
                ("model", SVR(kernel="rbf")),
            ]),
            "param_grid": {
                "features__include_newspaper": [True, False],
                "model__C": [10.0, 50.0, 100.0, 250.0],
                "model__gamma": ["scale", 0.05, 0.1],
                "model__epsilon": [0.05, 0.1, 0.25],
            },
        },
        {
            "name": "RandomForest",
            "estimator": Pipeline([
                ("features", AdvertisingFeatureEngineer(include_nonlinear=False)),
                ("model", RandomForestRegressor(random_state=RANDOM_STATE)),
            ]),
            "param_grid": {
                "features__include_newspaper": [False, True],
                "model__n_estimators": [150, 300],
                "model__max_depth": [None, 8],
                "model__min_samples_leaf": [1, 2],
            },
        },
        {
            "name": "ExtraTrees",
            "estimator": Pipeline([
                ("features", AdvertisingFeatureEngineer(include_nonlinear=False)),
                ("model", ExtraTreesRegressor(random_state=RANDOM_STATE)),
            ]),
            "param_grid": {
                "features__include_newspaper": [False, True],
                "model__n_estimators": [150, 300],
                "model__max_depth": [None, 10],
                "model__min_samples_leaf": [1, 2],
            },
        },
        {
            "name": "GradientBoosting",
            "estimator": Pipeline([
                ("features", AdvertisingFeatureEngineer(include_nonlinear=False)),
                ("model", GradientBoostingRegressor(random_state=RANDOM_STATE)),
            ]),
            "param_grid": {
                "features__include_newspaper": [False, True],
                "model__n_estimators": [150, 250],
                "model__learning_rate": [0.04, 0.08],
                "model__max_depth": [2, 3],
                "model__subsample": [0.9, 1.0],
            },
        },
    ]


def _evaluate_cv(
    estimator: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: RepeatedKFold,
) -> dict[str, float]:
    scoring = {
        "rmse": make_scorer(root_mean_squared_error, greater_is_better=False),
        "mae": make_scorer(mean_absolute_error, greater_is_better=False),
        "r2": "r2",
    }
    cv_res = cross_validate(estimator, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
    rmse_scores = -cv_res["test_rmse"]
    mae_scores = -cv_res["test_mae"]
    r2_scores = cv_res["test_r2"]
    return {
        "cv_rmse_mean": round(float(np.mean(rmse_scores)), 4),
        "cv_rmse_std": round(float(np.std(rmse_scores)), 4),
        "cv_mae_mean": round(float(np.mean(mae_scores)), 4),
        "cv_mae_std": round(float(np.std(mae_scores)), 4),
        "cv_r2_mean": round(float(np.mean(r2_scores)), 5),
        "cv_r2_std": round(float(np.std(r2_scores)), 5),
    }


def train_and_select_models(
    df: pd.DataFrame,
    model_path: Path = BEST_MODEL_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
) -> dict[str, Any]:
    """Train, tune, compare models via RepeatedKFold CV, and persist the best model."""
    X_train, X_test, y_train, y_test = split_dataset(df)
    tune_cv = KFold(n_splits=CV_N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    cv = RepeatedKFold(n_splits=CV_N_SPLITS, n_repeats=CV_N_REPEATS, random_state=RANDOM_STATE)
    logger = logging.getLogger(__name__)

    leaderboard: list[dict[str, Any]] = []
    fitted_models: dict[str, Any] = {}

    for spec in _build_candidate_specs():
        name = spec["name"]
        start_time = time.perf_counter()

        if spec["param_grid"]:
            search = GridSearchCV(
                estimator=spec["estimator"],
                param_grid=spec["param_grid"],
                scoring="neg_root_mean_squared_error",
                cv=tune_cv,
                n_jobs=1,
                refit=True,
            )
            search.fit(X_train, y_train)
            best_est = search.best_estimator_
            best_params = search.best_params_
        else:
            best_est = spec["estimator"]
            best_est.fit(X_train, y_train)
            best_params = {}

        cv_stats = _evaluate_cv(best_est, X_train, y_train, cv)
        train_metrics = compute_regression_metrics(y_train.to_numpy(), best_est.predict(X_train))
        test_metrics = compute_regression_metrics(y_test.to_numpy(), best_est.predict(X_test))
        elapsed = round(time.perf_counter() - start_time, 3)
        logger.info("  %-20s | CV RMSE=%.4f (±%.4f) | Test R2=%.5f | %.2fs", name, cv_stats["cv_rmse_mean"], cv_stats["cv_rmse_std"], test_metrics["r2"], elapsed)

        fitted_models[name] = best_est
        leaderboard.append({
            "model_name": name,
            "best_params": best_params,
            "fit_seconds": elapsed,
            **cv_stats,
            "train_rmse": train_metrics["rmse"],
            "train_r2": train_metrics["r2"],
            "test_rmse": test_metrics["rmse"],
            "test_mae": test_metrics["mae"],
            "test_r2": test_metrics["r2"],
            "test_mape_pct": test_metrics["mape_pct"],
            "test_max_error": test_metrics["max_error"],
        })

    # Add a Stacking Ensemble of top diverse families (Domain_Ridge, SVR_RBF, GradientBoosting, ExtraTrees)
    stack_start = time.perf_counter()
    stack_estimators = [
        ("domain_ridge", fitted_models["Domain_Ridge"]),
        ("poly_ridge", fitted_models["Polynomial_Ridge"]),
        ("svr", fitted_models["SVR_RBF"]),
        ("gbr", fitted_models["GradientBoosting"]),
    ]
    stack_model = StackingRegressor(
        estimators=stack_estimators,
        final_estimator=Ridge(alpha=1.0),
        cv=5,
        n_jobs=1,
    )
    stack_model.fit(X_train, y_train)
    stack_cv = _evaluate_cv(stack_model, X_train, y_train, cv)
    stack_train = compute_regression_metrics(y_train.to_numpy(), stack_model.predict(X_train))
    stack_test = compute_regression_metrics(y_test.to_numpy(), stack_model.predict(X_test))
    fitted_models["Stacking_Ensemble"] = stack_model
    leaderboard.append({
        "model_name": "Stacking_Ensemble",
        "best_params": {"base_models": [n for n, _ in stack_estimators], "final_estimator": "Ridge(alpha=1.0)"},
        "fit_seconds": round(time.perf_counter() - stack_start, 3),
        **stack_cv,
        "train_rmse": stack_train["rmse"],
        "train_r2": stack_train["r2"],
        "test_rmse": stack_test["rmse"],
        "test_mae": stack_test["mae"],
        "test_r2": stack_test["r2"],
        "test_mape_pct": stack_test["mape_pct"],
        "test_max_error": stack_test["max_error"],
    })

    # Select best model strictly by lowest Repeated CV RMSE (no test-set leakage)
    leaderboard.sort(key=lambda row: row["cv_rmse_mean"])
    best_entry = leaderboard[0]
    best_name = best_entry["model_name"]
    best_model = fitted_models[best_name]

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, model_path)

    metadata = {
        "best_model_name": best_name,
        "selection_criterion": f"Lowest {CV_N_SPLITS}x{CV_N_REPEATS} RepeatedKFold CV RMSE on training set",
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "feature_columns": list(FEATURE_COLUMNS),
        "target_column": TARGET_COLUMN,
        "best_model_summary": best_entry,
        "leaderboard": leaderboard,
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "best_model_name": best_name,
        "best_model": best_model,
        "fitted_models": fitted_models,
        "leaderboard": leaderboard,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "metadata": metadata,
    }
