"""End-to-end orchestrator for CodeAlpha Task 4: Sales Prediction Using Python."""

from __future__ import annotations

import logging

from src.data_prep import prepare_and_save_data
from src.eda import compute_eda_statistics, generate_eda_plots
from src.evaluate import run_full_evaluation
from src.train import train_and_select_models

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def run_pipeline() -> dict:
    """Run the full end-to-end data science workflow."""
    logger.info("Step 1/4: Loading, validating, cleaning, and enriching dataset...")
    df, audit = prepare_and_save_data()
    logger.info(
        "Dataset ready: %d rows (%d duplicates removed, %d invalid rows removed).",
        audit["n_rows_clean"],
        audit["duplicate_rows_removed"],
        audit["invalid_rows_removed"],
    )

    logger.info("Step 2/4: Computing EDA statistics and generating EDA figures...")
    eda_stats = compute_eda_statistics(df)
    eda_plots = generate_eda_plots(df)
    logger.info("Generated %d EDA plots.", len(eda_plots))

    logger.info("Step 3/4: Training, tuning, and benchmarking regression models...")
    train_result = train_and_select_models(df)
    best_summary = train_result["metadata"]["best_model_summary"]
    logger.info(
        "Selected model: %s | CV RMSE=%.4f (±%.4f) | Test RMSE=%.4f | Test R2=%.5f | Test MAE=%.4f",
        best_summary["model_name"],
        best_summary["cv_rmse_mean"],
        best_summary["cv_rmse_std"],
        best_summary["test_rmse"],
        best_summary["test_r2"],
        best_summary["test_mae"],
    )

    logger.info("Step 4/4: Running diagnostics, bootstrap CIs, sensitivity & insights report...")
    summary = run_full_evaluation(
        df=df,
        audit=audit,
        eda_stats=eda_stats,
        train_result=train_result,
    )
    logger.info("End-to-end pipeline complete. Artifacts saved to models/ and reports/.")
    return summary


if __name__ == "__main__":
    run_pipeline()
