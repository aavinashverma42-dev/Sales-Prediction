"""Data loading, validation, cleaning, and EDA dataset enrichment."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import CLEAN_DATA_PATH, FEATURE_COLUMNS, RAW_DATA_PATH, TARGET_COLUMN

REQUIRED_COLUMNS: tuple[str, ...] = FEATURE_COLUMNS + (TARGET_COLUMN,)


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw advertising CSV and drop any unnamed index column."""
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {path}")

    df = pd.read_csv(path)
    unnamed_cols = [col for col in df.columns if col == "" or str(col).startswith("Unnamed:")]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    return df.loc[:, list(REQUIRED_COLUMNS)].copy()


def _detect_iqr_outliers(series: pd.Series) -> dict[str, Any]:
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    mask = (series < lower) | (series > upper)
    return {
        "count": int(mask.sum()),
        "lower_bound": round(lower, 4),
        "upper_bound": round(upper, 4),
        "indices": [int(i) for i in series.index[mask].tolist()],
    }


def clean_and_validate_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate schema, enforce numeric types, check nulls/duplicates/anomalies."""
    cleaned = df.copy()
    n_rows_raw = len(cleaned)

    for col in REQUIRED_COLUMNS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    missing_before = {col: int(cleaned[col].isna().sum()) for col in REQUIRED_COLUMNS}
    cleaned = cleaned.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)

    # Impute any missing feature values with median (if present in future batches)
    for col in FEATURE_COLUMNS:
        if cleaned[col].isna().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())

    duplicate_count = int(cleaned.duplicated().sum())
    if duplicate_count > 0:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    negative_counts = {col: int((cleaned[col] < 0).sum()) for col in REQUIRED_COLUMNS}
    invalid_rows_mask = (cleaned[list(FEATURE_COLUMNS)] < 0).any(axis=1) | (cleaned[TARGET_COLUMN] <= 0)
    invalid_row_count = int(invalid_rows_mask.sum())
    if invalid_row_count > 0:
        cleaned = cleaned.loc[~invalid_rows_mask].reset_index(drop=True)

    outliers = {col: _detect_iqr_outliers(cleaned[col]) for col in REQUIRED_COLUMNS}

    audit = {
        "n_rows_raw": int(n_rows_raw),
        "n_rows_clean": int(len(cleaned)),
        "missing_before_cleaning": missing_before,
        "missing_after_cleaning": {col: int(cleaned[col].isna().sum()) for col in REQUIRED_COLUMNS},
        "duplicate_rows_removed": duplicate_count,
        "negative_value_counts": negative_counts,
        "invalid_rows_removed": invalid_row_count,
        "iqr_outliers": outliers,
    }
    return cleaned, audit


def enrich_for_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Create business-readable columns for EDA and marketing segmentation."""
    enriched = df.copy()
    total_spend = enriched["TV"] + enriched["Radio"] + enriched["Newspaper"]
    safe_total = total_spend.replace(0.0, np.nan)

    enriched["Total_Spend"] = total_spend.round(2)
    enriched["TV_Share"] = (enriched["TV"] / safe_total).fillna(0.0).round(4)
    enriched["Radio_Share"] = (enriched["Radio"] / safe_total).fillna(0.0).round(4)
    enriched["Newspaper_Share"] = (enriched["Newspaper"] / safe_total).fillna(0.0).round(4)
    enriched["TV_x_Radio"] = (enriched["TV"] * enriched["Radio"]).round(2)
    enriched["Sales_Per_100_Spend"] = ((enriched["Sales"] / safe_total) * 100.0).fillna(0.0).round(3)

    # Spend tier segmentation for business reporting (tertiles of total spend)
    enriched["Budget_Segment"] = pd.qcut(
        enriched["Total_Spend"],
        q=3,
        labels=["Low Budget", "Medium Budget", "High Budget"],
    ).astype(str)

    # Dominant channel platform
    channel_values = enriched[list(FEATURE_COLUMNS)]
    enriched["Dominant_Platform"] = channel_values.idxmax(axis=1)
    return enriched


def prepare_and_save_data(
    raw_path: Path = RAW_DATA_PATH,
    clean_path: Path = CLEAN_DATA_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run full data ingestion, cleaning, enrichment, and persistence."""
    raw_df = load_raw_data(raw_path)
    clean_df, audit = clean_and_validate_data(raw_df)
    enriched_df = enrich_for_analysis(clean_df)

    clean_path.parent.mkdir(parents=True, exist_ok=True)
    enriched_df.to_csv(clean_path, index=False)
    return enriched_df, audit
