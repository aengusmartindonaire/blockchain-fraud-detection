"""Stratified data splitting and SMOTE oversampling."""

import logging

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


class DataSplitter:
    """Splits data into train/validation/test sets with optional SMOTE resampling.

    The split is stratified to preserve class proportions across all sets.
    SMOTE is applied only to the training set to avoid data leakage.
    """

    def __init__(self, config: dict):
        split_cfg = config["splitting"]
        self.train_ratio = split_cfg["train_ratio"]
        self.val_ratio = split_cfg["val_ratio"]
        self.test_ratio = split_cfg["test_ratio"]
        self.random_state = split_cfg["random_state"]
        self.stratify = split_cfg.get("stratify", True)

        smote_cfg = config.get("smote", {})
        self.smote_enabled = smote_cfg.get("enabled", True)
        self.smote_strategy = smote_cfg.get("sampling_strategy", "not majority")
        self.smote_random_state = smote_cfg.get("random_state", 42)

    def split(
        self, X: pd.DataFrame, y: pd.Series
    ) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
        """Split data into train/val/test and optionally apply SMOTE to training set.

        Args:
            X: Feature DataFrame.
            y: Target Series.

        Returns:
            Tuple of (X_train, y_train, X_val, y_val, X_test, y_test).
            If SMOTE is enabled, X_train and y_train are the resampled versions.
        """
        stratify_col = y if self.stratify else None

        # First split: train vs (val + test)
        val_test_ratio = self.val_ratio + self.test_ratio
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y,
            test_size=val_test_ratio,
            random_state=self.random_state,
            stratify=stratify_col,
        )

        # Second split: val vs test (split the temp set 50/50)
        test_fraction = self.test_ratio / val_test_ratio
        stratify_temp = y_temp if self.stratify else None
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=test_fraction,
            random_state=self.random_state,
            stratify=stratify_temp,
        )

        logger.info(
            "Split sizes — train: %d, val: %d, test: %d",
            len(X_train), len(X_val), len(X_test),
        )
        _log_distribution("Train (before SMOTE)", y_train)

        # Apply SMOTE to training set only
        if self.smote_enabled:
            smote = SMOTE(
                sampling_strategy=self.smote_strategy,
                random_state=self.smote_random_state,
            )
            X_train, y_train = smote.fit_resample(X_train, y_train)
            logger.info("SMOTE applied — training set resampled to %d rows", len(X_train))
            _log_distribution("Train (after SMOTE)", y_train)

        return X_train, y_train, X_val, y_val, X_test, y_test


def _log_distribution(label: str, y: pd.Series) -> None:
    """Log class distribution for a target series."""
    counts = y.value_counts().sort_index()
    pcts = y.value_counts(normalize=True).sort_index().mul(100).round(1)
    summary = pd.DataFrame({"count": counts, "pct": pcts})
    logger.info("%s distribution:\n%s", label, summary.to_string())
