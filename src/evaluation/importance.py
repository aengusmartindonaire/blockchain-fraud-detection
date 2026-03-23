"""Permutation-based feature importance analysis."""

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

logger = logging.getLogger(__name__)


def compute_importance(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    n_repeats: int = 30,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute permutation feature importance for a trained model.

    Args:
        model: A trained sklearn-compatible estimator.
        X: Feature matrix (test or validation set).
        y: True labels.
        n_repeats: Number of permutation repeats per feature.
        random_state: Random state for reproducibility.

    Returns:
        DataFrame with columns ``feature``, ``importance_mean``, ``importance_std``,
        sorted by importance descending.
    """
    result = permutation_importance(
        model, X, y,
        n_repeats=n_repeats,
        random_state=random_state,
        scoring="accuracy",
    )

    df = pd.DataFrame({
        "feature": X.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)

    logger.info(
        "Top 3 features: %s",
        ", ".join(f"{r.feature} ({r.importance_mean:.4f})" for _, r in df.head(3).iterrows()),
    )
    return df


def compare_importance(
    models: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    n_repeats: int = 30,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute and merge feature importance across multiple models.

    Args:
        models: Dict mapping model name to trained sklearn estimator.
        X: Feature matrix.
        y: True labels.
        n_repeats: Permutation repeats.
        random_state: Random state.

    Returns:
        DataFrame with ``feature`` column and one ``{model_name}_importance``
        column per model, sorted by average importance descending.
    """
    merged = pd.DataFrame({"feature": X.columns})

    for name, model in models.items():
        imp = compute_importance(model, X, y, n_repeats=n_repeats, random_state=random_state)
        imp = imp.rename(columns={
            "importance_mean": f"{name}_importance",
            "importance_std": f"{name}_std",
        })
        merged = merged.merge(imp[["feature", f"{name}_importance", f"{name}_std"]], on="feature")

    # Sort by average importance across models
    imp_cols = [c for c in merged.columns if c.endswith("_importance")]
    merged["avg_importance"] = merged[imp_cols].mean(axis=1)
    merged = merged.sort_values("avg_importance", ascending=False).reset_index(drop=True)

    return merged
