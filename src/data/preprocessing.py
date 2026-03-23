"""Feature encoding, scaling, and outlier handling."""

import logging
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

logger = logging.getLogger(__name__)


class Preprocessor:
    """Encodes categorical features, scales numerical features, and maps target labels.

    Fitted encoders and scalers are saved to disk so they can be reloaded
    for inference on new data.
    """

    def __init__(self, config: dict):
        self.drop_columns: list[str] = config["data"]["drop_columns"]
        self.categorical_columns: list[str] = config["data"]["categorical_columns"]
        self.scale_columns: list[str] = config["data"]["scale_columns"]
        self.target_column: str = config["data"]["target_column"]
        self.target_labels: dict[str, int] = config["data"]["target_labels"]

        self.outlier_cfg = config.get("outliers", {})

        self.encoders: dict[str, LabelEncoder] = {}
        self.scaler: Optional[MinMaxScaler] = None
        self._is_fitted = False

    def fit_transform(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        """Fit on the data and return transformed features and encoded target.

        Args:
            df: Raw DataFrame from the loader.

        Returns:
            Tuple of (X features DataFrame, y target Series).
        """
        df = df.copy()

        # Drop identifier columns
        cols_to_drop = [c for c in self.drop_columns if c in df.columns]
        df = df.drop(columns=cols_to_drop)
        logger.info("Dropped columns: %s", cols_to_drop)

        # Separate target
        y = df[self.target_column].map(self.target_labels)
        df = df.drop(columns=[self.target_column])

        # Optional outlier capping
        if self.outlier_cfg.get("enabled", False):
            df = self._cap_outliers(df)

        # Encode categoricals
        for col in self.categorical_columns:
            if col not in df.columns:
                continue
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            self.encoders[col] = le
            logger.info("Encoded '%s': %d unique values", col, len(le.classes_))

        # Scale numerical features
        scale_cols = [c for c in self.scale_columns if c in df.columns]
        self.scaler = MinMaxScaler()
        df[scale_cols] = self.scaler.fit_transform(df[scale_cols])
        logger.info("Scaled %d numerical columns to [0, 1]", len(scale_cols))

        self._is_fitted = True
        return df, y

    def transform(self, df: pd.DataFrame) -> tuple[pd.DataFrame, Optional[pd.Series]]:
        """Transform new data using already-fitted encoders and scaler.

        Args:
            df: Raw DataFrame to transform.

        Returns:
            Tuple of (X features DataFrame, y target Series or None).
        """
        if not self._is_fitted:
            raise RuntimeError("Preprocessor has not been fitted. Call fit_transform() first.")

        df = df.copy()
        cols_to_drop = [c for c in self.drop_columns if c in df.columns]
        df = df.drop(columns=cols_to_drop)

        y = None
        if self.target_column in df.columns:
            y = df[self.target_column].map(self.target_labels)
            df = df.drop(columns=[self.target_column])

        if self.outlier_cfg.get("enabled", False):
            df = self._cap_outliers(df)

        for col, le in self.encoders.items():
            if col in df.columns:
                df[col] = le.transform(df[col])

        scale_cols = [c for c in self.scale_columns if c in df.columns]
        df[scale_cols] = self.scaler.transform(df[scale_cols])

        return df, y

    def _cap_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cap outliers using IQR method."""
        multiplier = self.outlier_cfg.get("iqr_multiplier", 1.5)
        for col in self.outlier_cfg.get("columns", []):
            if col not in df.columns:
                continue
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - multiplier * iqr
            upper = q3 + multiplier * iqr
            before = ((df[col] < lower) | (df[col] > upper)).sum()
            df[col] = np.clip(df[col], lower, upper)
            logger.info("Capped %d outliers in '%s' to [%.2f, %.2f]", before, col, lower, upper)
        return df

    def save(self, directory: str) -> None:
        """Save fitted encoders and scaler to disk."""
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.encoders, out / "encoders.joblib")
        joblib.dump(self.scaler, out / "scaler.joblib")
        joblib.dump(self.target_labels, out / "target_labels.joblib")
        logger.info("Saved preprocessor artifacts to %s", out)

    def load(self, directory: str) -> None:
        """Load previously fitted encoders and scaler from disk."""
        d = Path(directory)
        self.encoders = joblib.load(d / "encoders.joblib")
        self.scaler = joblib.load(d / "scaler.joblib")
        self.target_labels = joblib.load(d / "target_labels.joblib")
        self._is_fitted = True
        logger.info("Loaded preprocessor artifacts from %s", d)
