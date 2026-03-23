"""Tests for all visualization functions — verify files are created and no errors raised."""

import numpy as np
import pandas as pd
import pytest
from sklearn.neighbors import KNeighborsClassifier

from src.data.loader import load_config, load_data
from src.data.preprocessing import Preprocessor
from src.data.splitter import DataSplitter
from src.evaluation.importance import compare_importance, compute_importance
from src.evaluation.metrics import compute_metrics
from src.visualization.distributions import (
    plot_class_bar,
    plot_class_comparison,
    plot_class_distribution,
)
from src.visualization.evaluation_plots import (
    plot_confusion_matrix,
    plot_metric_comparison,
    plot_roc_curves,
)
from src.visualization.feature_plots import (
    plot_feature_boxplots,
    plot_feature_importance,
    plot_importance_comparison,
)
from src.visualization.tuning_curves import plot_tuning_curve


CONFIG_PATH = "config/default.yaml"
DATA_PATH = "data/raw/fraud_data.csv"
SAMPLE_SIZE = 1000


@pytest.fixture(scope="module")
def config():
    return load_config(CONFIG_PATH)


@pytest.fixture(scope="module")
def artifacts(config):
    """Prepare small trained model + split data for all viz tests."""
    df = load_data(DATA_PATH).sample(n=SAMPLE_SIZE, random_state=42)
    proc = Preprocessor(config)
    X, y = proc.fit_transform(df)
    splitter = DataSplitter(config)
    X_tr, y_tr, X_val, y_val, X_te, y_te = splitter.split(X, y)

    model = KNeighborsClassifier(n_neighbors=3)
    model.fit(X_tr, y_tr)

    y_pred = model.predict(X_te)
    y_proba = model.predict_proba(X_te)

    metrics = compute_metrics(y_te, y_pred, y_proba)
    importance = compute_importance(model, X_te, y_te, n_repeats=5)

    return {
        "config": config,
        "model": model,
        "X_tr": X_tr, "y_tr": y_tr,
        "X_val": X_val, "y_val": y_val,
        "X_te": X_te, "y_te": y_te,
        "y_pred": y_pred, "y_proba": y_proba,
        "metrics": metrics,
        "importance": importance,
    }


# ── Distribution plots ──────────────────────────────────────────


class TestDistributionPlots:
    def test_pie_chart_saves(self, artifacts, tmp_path):
        path = str(tmp_path / "pie.png")
        plot_class_distribution(artifacts["y_te"], output_path=path, config=artifacts["config"])
        assert (tmp_path / "pie.png").exists()

    def test_comparison_saves(self, artifacts, tmp_path):
        path = str(tmp_path / "compare.png")
        plot_class_comparison(
            artifacts["y_te"], artifacts["y_tr"],
            output_path=path, config=artifacts["config"],
        )
        assert (tmp_path / "compare.png").exists()

    def test_bar_chart_saves(self, artifacts, tmp_path):
        path = str(tmp_path / "bar.png")
        plot_class_bar(artifacts["y_te"], output_path=path, config=artifacts["config"])
        assert (tmp_path / "bar.png").exists()


# ── Tuning curves ───────────────────────────────────────────────


class TestTuningCurves:
    def test_tuning_curve_saves(self, artifacts, tmp_path):
        # Fake tuning results
        results = [
            {"params": {"n_neighbors": k}, "train_accuracy": 0.99 - k * 0.01, "val_accuracy": 0.95 - k * 0.01}
            for k in range(1, 11)
        ]
        path = str(tmp_path / "tune.png")
        plot_tuning_curve(results, "n_neighbors", model_name="KNN", output_path=path)
        assert (tmp_path / "tune.png").exists()

    def test_log_scale_saves(self, artifacts, tmp_path):
        results = [
            {"params": {"var_smoothing": v}, "train_accuracy": 0.95, "val_accuracy": 0.90 + i * 0.01}
            for i, v in enumerate([1e-9, 1e-7, 1e-5, 1e-3])
        ]
        path = str(tmp_path / "tune_log.png")
        plot_tuning_curve(results, "var_smoothing", log_scale=True, output_path=path)
        assert (tmp_path / "tune_log.png").exists()

    def test_few_points_no_error(self, tmp_path):
        results = [
            {"params": {"k": 1}, "train_accuracy": 0.9, "val_accuracy": 0.8},
            {"params": {"k": 2}, "train_accuracy": 0.85, "val_accuracy": 0.82},
        ]
        path = str(tmp_path / "tune_few.png")
        plot_tuning_curve(results, "k", output_path=path)
        assert (tmp_path / "tune_few.png").exists()


# ── Evaluation plots ────────────────────────────────────────────


class TestEvaluationPlots:
    def test_confusion_matrix_saves(self, artifacts, tmp_path):
        cm = artifacts["metrics"]["confusion_matrix"]
        path = str(tmp_path / "cm.png")
        plot_confusion_matrix(cm, output_path=path, config=artifacts["config"])
        assert (tmp_path / "cm.png").exists()

    def test_normalized_cm_saves(self, artifacts, tmp_path):
        cm = artifacts["metrics"]["confusion_matrix_normalized"]
        path = str(tmp_path / "cm_norm.png")
        plot_confusion_matrix(cm, normalize=True, output_path=path)
        assert (tmp_path / "cm_norm.png").exists()

    def test_roc_curves_saves(self, artifacts, tmp_path):
        path = str(tmp_path / "roc.png")
        plot_roc_curves(
            artifacts["y_te"], artifacts["y_proba"],
            model_name="KNN", output_path=path, config=artifacts["config"],
        )
        assert (tmp_path / "roc.png").exists()

    def test_metric_comparison_saves(self, artifacts, tmp_path):
        path = str(tmp_path / "compare.png")
        plot_metric_comparison(
            {"KNN": artifacts["metrics"], "KNN_copy": artifacts["metrics"]},
            output_path=path, config=artifacts["config"],
        )
        assert (tmp_path / "compare.png").exists()

    def test_metric_comparison_single_model(self, artifacts, tmp_path):
        path = str(tmp_path / "single.png")
        plot_metric_comparison({"KNN": artifacts["metrics"]}, output_path=path)
        assert (tmp_path / "single.png").exists()


# ── Feature plots ───────────────────────────────────────────────


class TestFeaturePlots:
    def test_importance_bar_saves(self, artifacts, tmp_path):
        path = str(tmp_path / "imp.png")
        plot_feature_importance(
            artifacts["importance"], model_name="KNN",
            output_path=path, config=artifacts["config"],
        )
        assert (tmp_path / "imp.png").exists()

    def test_importance_top_n(self, artifacts, tmp_path):
        path = str(tmp_path / "imp_top.png")
        plot_feature_importance(artifacts["importance"], top_n=3, output_path=path)
        assert (tmp_path / "imp_top.png").exists()

    def test_importance_comparison_saves(self, artifacts, tmp_path):
        merged = compare_importance(
            {"knn": artifacts["model"]},
            artifacts["X_te"], artifacts["y_te"],
            n_repeats=5,
        )
        path = str(tmp_path / "imp_compare.png")
        plot_importance_comparison(merged, output_path=path, config=artifacts["config"])
        assert (tmp_path / "imp_compare.png").exists()

    def test_boxplots_save(self, artifacts, tmp_path):
        path = str(tmp_path / "box.png")
        plot_feature_boxplots(
            artifacts["X_te"], artifacts["y_te"],
            features=["session_duration", "login_frequency"],
            output_path=path, config=artifacts["config"],
        )
        assert (tmp_path / "box.png").exists()

    def test_single_boxplot(self, artifacts, tmp_path):
        path = str(tmp_path / "box_single.png")
        plot_feature_boxplots(
            artifacts["X_te"], artifacts["y_te"],
            features=["session_duration"],
            output_path=path,
        )
        assert (tmp_path / "box_single.png").exists()
