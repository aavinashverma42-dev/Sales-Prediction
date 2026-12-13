"""Centralized configuration and paths for the Sales Prediction project."""

from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_PATH: Path = DATA_DIR / "raw" / "advertising.csv"
CLEAN_DATA_PATH: Path = DATA_DIR / "processed" / "advertising_clean.csv"

MODELS_DIR: Path = BASE_DIR / "models"
BEST_MODEL_PATH: Path = MODELS_DIR / "best_sales_model.joblib"
MODEL_METADATA_PATH: Path = MODELS_DIR / "model_metadata.json"

REPORTS_DIR: Path = BASE_DIR / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
METRICS_SUMMARY_PATH: Path = REPORTS_DIR / "metrics_summary.json"
MARKETING_INSIGHTS_PATH: Path = REPORTS_DIR / "marketing_insights.md"

FEATURE_COLUMNS: tuple[str, ...] = ("TV", "Radio", "Newspaper")
TARGET_COLUMN: str = "Sales"

RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20
CV_N_SPLITS: int = 5
CV_N_REPEATS: int = 5
BOOTSTRAP_ITERATIONS: int = 1000
