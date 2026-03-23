"""Model evaluation metrics: accuracy, precision, recall, F1, confusion matrix, ROC-AUC, cross-validation."""

import json
import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import label_binarize

logger = logging.getLogger(__name__)

TARGET_NAMES = ["low_risk", "moderate_risk", "high_risk"]


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> dict:
    """Compute a full set of classification metrics.

    Args:
        y_true: Ground-truth labels (0, 1, 2).
        y_pred: Predicted labels.
        y_proba: Predicted class probabilities, shape (n, 3). Required for ROC-AUC.

    Returns:
        Dict with accuracy, per-class and macro precision/recall/F1,
        confusion matrix, and optionally ROC-AUC.
    """
    classes = sorted(np.unique(np.concatenate([y_true, y_pred])))

    result: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_per_class": _per_class_dict(
            precision_score(y_true, y_pred, average=None, labels=classes, zero_division=0), classes
        ),
        "recall_per_class": _per_class_dict(
            recall_score(y_true, y_pred, average=None, labels=classes, zero_division=0), classes
        ),
        "f1_per_class": _per_class_dict(
            f1_score(y_true, y_pred, average=None, labels=classes, zero_division=0), classes
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
        "confusion_matrix_normalized": confusion_matrix(
            y_true, y_pred, labels=classes, normalize="true"
        ).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, target_names=TARGET_NAMES[: len(classes)], output_dict=True, zero_division=0
        ),
    }

    if y_proba is not None:
        try:
            y_true_bin = label_binarize(y_true, classes=classes)
            result["roc_auc_macro"] = float(
                roc_auc_score(y_true_bin, y_proba, average="macro", multi_class="ovr")
            )
            result["roc_auc_per_class"] = _per_class_dict(
                roc_auc_score(y_true_bin, y_proba, average=None, multi_class="ovr"), classes
            )
        except ValueError as e:
            logger.warning("Could not compute ROC-AUC: %s", e)

    logger.info(
        "Metrics — accuracy: %.4f, F1 macro: %.4f%s",
        result["accuracy"],
        result["f1_macro"],
        f", ROC-AUC: {result['roc_auc_macro']:.4f}" if "roc_auc_macro" in result else "",
    )
    return result


def cross_validate(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    n_folds: int = 5,
    random_state: int = 42,
) -> dict:
    """Run stratified k-fold cross-validation.

    Args:
        model: An sklearn-compatible estimator (the underlying .model attribute).
        X: Feature matrix.
        y: Target vector.
        n_folds: Number of folds.
        random_state: Random state for reproducibility.

    Returns:
        Dict with per-fold scores, mean, and std.
    """
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")

    result = {
        "n_folds": n_folds,
        "fold_scores": [float(s) for s in scores],
        "mean": float(scores.mean()),
        "std": float(scores.std()),
    }
    logger.info(
        "Cross-validation (%d folds) — mean: %.4f +/- %.4f",
        n_folds, result["mean"], result["std"],
    )
    return result


def save_metrics(metrics: dict, path: str, model_name: str = "model") -> Path:
    """Save metrics dict to a JSON file.

    Args:
        metrics: The metrics dictionary from compute_metrics.
        path: Directory to write into.
        model_name: Used to name the output file.

    Returns:
        Path to the written JSON file.
    """
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    filepath = out / f"{model_name}_metrics.json"
    with open(filepath, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Saved metrics to %s", filepath)
    return filepath


def load_metrics(path: str) -> dict:
    """Load metrics from a JSON file."""
    with open(path) as f:
        return json.load(f)


def _per_class_dict(values: np.ndarray, classes: list) -> dict[str, float]:
    """Map an array of per-class values to a {class_label: value} dict."""
    names = TARGET_NAMES[: len(classes)]
    return {name: float(v) for name, v in zip(names, values)}
