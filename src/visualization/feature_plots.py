"""Feature importance bar charts and feature-by-class box plots."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TARGET_NAMES = ["low_risk", "moderate_risk", "high_risk"]


def plot_feature_importance(
    importance_df: pd.DataFrame,
    model_name: str = "Model",
    top_n: int | None = None,
    output_path: str | None = None,
    config: dict | None = None,
) -> plt.Figure:
    """Horizontal bar chart of permutation feature importance for a single model.

    Args:
        importance_df: DataFrame with ``feature``, ``importance_mean``, ``importance_std``.
        model_name: Name for the chart title.
        top_n: If set, only show the top N features.
        output_path: Save path.
        config: App config.

    Returns:
        The matplotlib Figure.
    """
    colors = _get_colors(config)
    dpi = _get_dpi(config)

    df = importance_df.sort_values("importance_mean", ascending=True)
    if top_n:
        df = df.tail(top_n)

    fig, ax = plt.subplots(figsize=(10, max(4, len(df) * 0.5)))
    ax.barh(
        df["feature"], df["importance_mean"],
        xerr=df["importance_std"],
        color=colors[0], edgecolor="black", linewidth=0.5,
        capsize=3,
    )
    ax.set_xlabel("Mean Importance", fontsize=12)
    ax.set_title(f"{model_name} — Feature Importance", fontsize=14, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    _save(fig, output_path, dpi)
    return fig


def plot_importance_comparison(
    comparison_df: pd.DataFrame,
    output_path: str | None = None,
    config: dict | None = None,
) -> plt.Figure:
    """Grouped bar chart comparing feature importance across multiple models.

    Args:
        comparison_df: DataFrame from ``compare_importance()`` with ``feature``
            column and ``{model}_importance`` columns.
        output_path: Save path.
        config: App config.

    Returns:
        The matplotlib Figure.
    """
    colors = _get_colors(config)
    dpi = _get_dpi(config)

    imp_cols = [c for c in comparison_df.columns if c.endswith("_importance")]
    model_names = [c.replace("_importance", "") for c in imp_cols]
    features = comparison_df["feature"].tolist()
    n_features = len(features)
    n_models = len(model_names)

    x = np.arange(n_features)
    width = 0.8 / n_models
    bar_colors = (colors * ((n_models // len(colors)) + 1))[:n_models]

    fig, ax = plt.subplots(figsize=(12, max(5, n_features * 0.45)))

    for i, (col, name, color) in enumerate(zip(imp_cols, model_names, bar_colors)):
        offset = (i - n_models / 2 + 0.5) * width
        ax.barh(x + offset, comparison_df[col], width, label=name,
                color=color, edgecolor="black", linewidth=0.5)

    ax.set_yticks(x)
    ax.set_yticklabels(features, fontsize=11)
    ax.set_xlabel("Mean Importance", fontsize=12)
    ax.set_title("Feature Importance Comparison", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.3)
    ax.invert_yaxis()

    fig.tight_layout()
    _save(fig, output_path, dpi)
    return fig


def plot_feature_boxplots(
    X: pd.DataFrame,
    y: pd.Series,
    features: list[str],
    output_path: str | None = None,
    config: dict | None = None,
) -> plt.Figure:
    """Box plots of selected features grouped by risk class.

    Args:
        X: Feature DataFrame.
        y: Target Series (0, 1, 2).
        features: List of feature column names to plot.
        output_path: Save path.
        config: App config.

    Returns:
        The matplotlib Figure.
    """
    colors = _get_colors(config)
    dpi = _get_dpi(config)

    n = len(features)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    df = X.copy()
    df["_target"] = y.values
    df["_label"] = df["_target"].map({i: TARGET_NAMES[i] for i in range(3)})

    for ax, feat in zip(axes, features):
        data_by_class = [
            df.loc[df["_target"] == c, feat].values
            for c in sorted(df["_target"].unique())
        ]
        bp = ax.boxplot(
            data_by_class,
            tick_labels=[TARGET_NAMES[c] for c in sorted(df["_target"].unique())],
            patch_artist=True,
            widths=0.6,
        )
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_title(feat, fontsize=13, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Feature Distributions by Risk Class", fontsize=14, fontweight="bold", y=1.02)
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
