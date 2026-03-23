"""Class distribution visualizations (pie and bar charts)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TARGET_NAMES = ["low_risk", "moderate_risk", "high_risk"]
DEFAULT_COLORS = ["xkcd:sky blue", "#137e6d", "#fdaa48"]


def plot_class_distribution(
    y: pd.Series,
    title: str = "Class Distribution",
    output_path: str | None = None,
    config: dict | None = None,
) -> plt.Figure:
    """Pie chart showing class proportions.

    Args:
        y: Target series with encoded labels (0, 1, 2).
        title: Chart title.
        output_path: If provided, save the figure to this path.
        config: Full app config (optional, for colors/dpi).

    Returns:
        The matplotlib Figure.
    """
    colors = _get_colors(config)
    dpi = _get_dpi(config)

    counts = y.value_counts().sort_index()
    labels = [TARGET_NAMES[i] for i in counts.index]

    fig, ax = plt.subplots(figsize=(8, 8))
    wedges, texts, autotexts = ax.pie(
        counts.values,
        labels=labels,
        colors=colors[: len(counts)],
        autopct="%1.1f%%",
        startangle=90,
        textprops={"fontsize": 12},
    )
    for t in autotexts:
        t.set_fontsize(11)
        t.set_fontweight("bold")
    ax.set_title(title, fontsize=14, fontweight="bold")

    fig.tight_layout()
    _save(fig, output_path, dpi)
    return fig


def plot_class_comparison(
    y_before: pd.Series,
    y_after: pd.Series,
    output_path: str | None = None,
    config: dict | None = None,
) -> plt.Figure:
    """Side-by-side pie charts: before and after SMOTE.

    Args:
        y_before: Target series before resampling.
        y_after: Target series after resampling.
        output_path: If provided, save the figure.
        config: Full app config (optional).

    Returns:
        The matplotlib Figure.
    """
    colors = _get_colors(config)
    dpi = _get_dpi(config)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7))

    for ax, y, subtitle in [
        (ax1, y_before, "Before SMOTE"),
        (ax2, y_after, "After SMOTE"),
    ]:
        counts = y.value_counts().sort_index()
        labels = [TARGET_NAMES[i] for i in counts.index]
        ax.pie(
            counts.values,
            labels=labels,
            colors=colors[: len(counts)],
            autopct="%1.1f%%",
            startangle=90,
            textprops={"fontsize": 11},
        )
        ax.set_title(subtitle, fontsize=13, fontweight="bold")

    fig.suptitle("Class Distribution", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, output_path, dpi)
    return fig


def plot_class_bar(
    y: pd.Series,
    title: str = "Class Counts",
    output_path: str | None = None,
    config: dict | None = None,
) -> plt.Figure:
    """Bar chart of class counts with labels on each bar.

    Args:
        y: Target series.
        title: Chart title.
        output_path: If provided, save the figure.
        config: Full app config (optional).

    Returns:
        The matplotlib Figure.
    """
    colors = _get_colors(config)
    dpi = _get_dpi(config)

    counts = y.value_counts().sort_index()
    labels = [TARGET_NAMES[i] for i in counts.index]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, counts.values, color=colors[: len(counts)], edgecolor="black", linewidth=0.5)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 50, f"{int(h):,}", ha="center", va="bottom", fontsize=11)

    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    _save(fig, output_path, dpi)
    return fig


# ── helpers ─────────────────────────────────────────────────────

def _get_colors(config: dict | None) -> list[str]:
    if config:
        c = config.get("visualization", {}).get("colors", {})
        return [c.get("primary", DEFAULT_COLORS[0]),
                c.get("secondary", DEFAULT_COLORS[1]),
                c.get("accent", DEFAULT_COLORS[2])]
    return DEFAULT_COLORS


def _get_dpi(config: dict | None) -> int:
    if config:
        return config.get("visualization", {}).get("dpi", 300)
    return 300


def _save(fig: plt.Figure, path: str | None, dpi: int) -> None:
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
