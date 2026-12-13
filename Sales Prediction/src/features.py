"""Reusable scikit-learn feature engineering transformers for Sales Prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import FEATURE_COLUMNS


class AdvertisingFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create domain-informed interaction and diminishing-return features.

    All transformations are strictly row-wise (stateless across rows),
    preventing any data leakage across train/validation/test splits.
    """

    def __init__(
        self,
        include_interactions: bool = True,
        include_nonlinear: bool = True,
        include_newspaper: bool = True,
    ) -> None:
        self.include_interactions = include_interactions
        self.include_nonlinear = include_nonlinear
        self.include_newspaper = include_newspaper

    def fit(self, X: pd.DataFrame | np.ndarray, y: np.ndarray | None = None) -> "AdvertisingFeatureEngineer":
        """Fit transformer (stateless, validates input columns)."""
        _ = self._to_dataframe(X)
        self.feature_names_out_ = self.get_feature_names_out()
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Transform raw advertising spend columns into engineered feature array."""
        df = self._to_dataframe(X)
        tv = np.clip(df["TV"].to_numpy(dtype=float), a_min=0.0, a_max=None)
        radio = np.clip(df["Radio"].to_numpy(dtype=float), a_min=0.0, a_max=None)
        newspaper = np.clip(df["Newspaper"].to_numpy(dtype=float), a_min=0.0, a_max=None)

        cols: list[np.ndarray] = [tv, radio]
        if self.include_newspaper:
            cols.append(newspaper)

        if self.include_interactions:
            cols.append(tv * radio)
            if self.include_newspaper:
                cols.append(tv * newspaper)
                cols.append(radio * newspaper)

        if self.include_nonlinear:
            cols.extend([
                np.sqrt(tv),
                np.log1p(tv),
                np.sqrt(radio),
                tv ** 2,
                radio ** 2,
            ])

        return np.column_stack(cols)

    def get_feature_names_out(self, input_features: list[str] | None = None) -> np.ndarray:
        """Return output feature names aligned with transform() columns."""
        names = ["TV", "Radio"]
        if self.include_newspaper:
            names.append("Newspaper")
        if self.include_interactions:
            names.append("TV_x_Radio")
            if self.include_newspaper:
                names.extend(["TV_x_Newspaper", "Radio_x_Newspaper"])
        if self.include_nonlinear:
            names.extend(["sqrt_TV", "log1p_TV", "sqrt_Radio", "TV_sq", "Radio_sq"])
        return np.array(names, dtype=object)

    @staticmethod
    def _to_dataframe(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            missing = [col for col in FEATURE_COLUMNS if col not in X.columns]
            if missing:
                raise ValueError(f"Missing required feature columns: {missing}")
            return X.loc[:, list(FEATURE_COLUMNS)].copy()
        arr = np.asarray(X, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != len(FEATURE_COLUMNS):
            raise ValueError(
                f"Expected 2D array with {len(FEATURE_COLUMNS)} columns {FEATURE_COLUMNS}, got shape {arr.shape}"
            )
        return pd.DataFrame(arr, columns=list(FEATURE_COLUMNS))
