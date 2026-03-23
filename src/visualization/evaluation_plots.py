"""Evaluation visualizations: confusion matrices, ROC curves, metric comparison."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

TARGET_NAMES = ["low_risk", "moderate_risk", "high_risk"]


def plot_confusion_matrix(
    cm: list[list] | np.ndarray,
    title: str = "Confusion Matrix",
    normalize: bool = False,
    output_path: str | None = None,
    config: dict | None = None,
) -> plt.Figure:
    """Heatmap of a confusion matrix.

    Args:
        cm: 3x3 confusion matrix (raw counts or normalized).
        title: Chart title.
        normalize: If True, format cells as percentages.
        output_path: Save path.
        config: App config.

    Returns:
        The matplotlib Figure.
    """
    dpi = _get_dpi(config)
    cm = np.array(cm)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, shrink=0.8)

    fmt = ".2%" if normalize else "d"
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            text = f"{val:{fmt}}" if normalize else f"{int(val):,}"
            ax.text(j, i, text, ha="center", va="center", fontsize=13,
                    color="white" if val > thresh else "black")

    ax.set_xticks(range(len(TARGET_NAMES)))
    ax.set_yticks(range(len(TARGET_NAMES)))
    ax.set_xticklabels(TARGET_NAMES, fontsize=11)
    ax.set_yticklabels(TARGET_NAMES, fontsize=11)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")

    fig.tight_layout()
    _save(fig, output_path, dpi)
    return fig


def plot_roc_curves(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    model_name: str = "Model",
    output_path: str | None = None,
    config: dict | None = None,
) -> plt.Figure:
    """One-vs-Rest ROC curves for each class plus macro average.

    Args:
        y_true: Ground-truth labels (0, 1, 2).
        y_proba: Predicted probabilities, shape (n, 3).
        model_name: Name for the title.
        output_path: Save path.
        config: App config.

    Returns:
        The matplotlib Figure.
    """
    colors = _get_colors(config)
    dpi = _get_dpi(config)
    classes = [0, 1, 2]

    y_bin = label_binarize(y_true, classes=classes)

    fig, ax = plt.subplots(figsize=(9, 7))

    fpr_all = {}
    tpr_all = {}
    roc_auc_all = {}

    line_colors = [colors[0], colors[1], colors[2]]

    for i, (cls, color) in enumerate(zip(classes, line_colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        roc_auc_all[i] = auc(fpr, tpr)
        fpr_all[i] = fpr
        tpr_all[i] = tpr
        ax.plot(fpr, tpr, color=color, linewidth=2,
                label=f"{TARGET_NAMES[i]} (AUC = {roc_auc_all[i]:.3f})")

    # Macro-average ROC
    all_fpr = np.unique(np.concatenate([fpr_all[i] for i in classes]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in classes:
        mean_tpr += np.interp(all_fpr, fpr_all[i], tpr_all[i])
    mean_tpr /= len(classes)
    macro_auc = auc(all_fpr, mean_tpr)
    ax.plot(all_fpr, mean_tpr, color=colors[3], linewidth=2, linestyle="--",
            label=f"Macro Average (AUC = {macro_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, alpha=0.5)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(f"{model_name} — ROC Curves (One-vs-Rest)", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    _save(fig, output_path, dpi)
    return fig


def plot_metric_comparison(
    model_metrics: dict[str, dict],
    output_path: str | None = None,
    config: dict | None = None,
) -> plt.Figure:
    """Grouped bar chart comparing key metrics across models.

    Args:
        model_metrics: Dict mapping model name to its metrics dict
            (from ``compute_metrics``).
        output_path: Save path.
        config: App config.

    Returns:
        The matplotlib Figure.
    """
    colors = _get_colors(config)
    dpi = _get_dpi(config)

    metric_keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
    model_names = list(model_metrics.keys())
    n_metrics = len(metric_keys)
    n_models = len(model_names)

    x = np.arange(n_metrics)
    width = 0.8 / n_models

    fig, ax = plt.subplots(figsize=(12, 6))

    bar_colors = (colors * ((n_models // len(colors)) + 1))[:n_models]

    for i, (name, metrics) in enumerate(model_metrics.items()):
        values = [metrics.get(k, 0) for k in metric_keys]
        offset = (i - n_models / 2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=name, color=bar_colors[i],
                      edgecolor="black", linewidth=0.5)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005,
                    f"{h:.2f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_ylim(0, 1.12)
    ax.set_title("Model Comparison", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    _save(fig, output_path, dpi)
    return fig


# ── helpers ─────────────────────────────────────────────────────

def _get_colors(config: dict | None) -> list[str]:
    defaults = ["xkcd:sky blue", "#137e6d", "#fdaa48", "#8C000F"]
    if config:
        c = config.get("visualization", {}).get("colors", {})
        return [c.get("primary", defaults[0]),
                c.get("secondary", defaults[1]),
                c.get("accent", defaults[2]),
                c.get("negative", defaults[3])]
    return defaults


def _get_dpi(config: dict | None) -> int:
    if config:
        return config.get("visualization", {}).get("dpi", 300)
    return 300


def _save(fig: plt.Figure, path: str | None, dpi: int) -> None:
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
