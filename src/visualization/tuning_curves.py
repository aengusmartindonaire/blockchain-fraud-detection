"""Hyperparameter tuning accuracy curves."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_tuning_curve(
    tuning_results: list[dict],
    param_name: str,
    model_name: str = "Model",
    log_scale: bool = False,
    output_path: str | None = None,
    config: dict | None = None,
) -> plt.Figure:
    """Plot training vs validation accuracy across a hyperparameter range.

    Args:
        tuning_results: List of dicts from BaseModel.tune()['results'],
            each with ``params``, ``train_accuracy``, ``val_accuracy``.
        param_name: The hyperparameter key to plot on the x-axis
            (e.g. ``n_neighbors`` or ``var_smoothing``).
        model_name: Name for the chart title.
        log_scale: If True, use log scale for the x-axis.
        output_path: If provided, save the figure.
        config: Full app config (optional).

    Returns:
        The matplotlib Figure.
    """
    colors = _get_colors(config)
    dpi = _get_dpi(config)

    # Extract only results that vary this single param
    param_vals = []
    train_accs = []
    val_accs = []
    for r in tuning_results:
        if param_name in r["params"]:
            param_vals.append(r["params"][param_name])
            train_accs.append(r["train_accuracy"])
            val_accs.append(r["val_accuracy"])

    param_vals = np.array(param_vals, dtype=float)
    train_accs = np.array(train_accs)
    val_accs = np.array(val_accs)

    # Sort by param value
    order = np.argsort(param_vals)
    param_vals = param_vals[order]
    train_accs = train_accs[order]
    val_accs = val_accs[order]

    fig, ax = plt.subplots(figsize=(10, 6))

    # Smooth interpolation if enough points
    if len(param_vals) >= 4:
        from scipy.interpolate import make_interp_spline

        if log_scale:
            x_plot = np.log10(param_vals)
        else:
            x_plot = param_vals

        x_smooth = np.linspace(x_plot.min(), x_plot.max(), 300)
        train_smooth = make_interp_spline(x_plot, train_accs, k=3)(x_smooth)
        val_smooth = make_interp_spline(x_plot, val_accs, k=3)(x_smooth)

        if log_scale:
            x_smooth_orig = 10 ** x_smooth
            x_scatter = param_vals
        else:
            x_smooth_orig = x_smooth
            x_scatter = param_vals

        ax.plot(x_smooth_orig, train_smooth, color=colors[0], linewidth=2, label="Training Accuracy")
        ax.plot(x_smooth_orig, val_smooth, color=colors[1], linewidth=2, label="Validation Accuracy")
        ax.scatter(x_scatter, train_accs, color=colors[0], s=40, zorder=5)
        ax.scatter(x_scatter, val_accs, color=colors[1], s=40, zorder=5)
    else:
        ax.plot(param_vals, train_accs, "o-", color=colors[0], linewidth=2, label="Training Accuracy")
        ax.plot(param_vals, val_accs, "o-", color=colors[1], linewidth=2, label="Validation Accuracy")

    if log_scale:
        ax.set_xscale("log")

    ax.set_xlabel(param_name, fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title(f"{model_name} — Hyperparameter Tuning", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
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
