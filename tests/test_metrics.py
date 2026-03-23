"""Tests for evaluation metrics and feature importance."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.data.loader import load_config, load_data
from src.data.preprocessing import Preprocessor
from src.data.splitter import DataSplitter
from src.evaluation.importance import compare_importance, compute_importance
from src.evaluation.metrics import (
    compute_metrics,
    cross_validate,
    load_metrics,
    save_metrics,
)

CONFIG_PATH = "config/default.yaml"
DATA_PATH = "data/raw/fraud_data.csv"
SAMPLE_SIZE = 2000


@pytest.fixture(scope="module")
def config():
    return load_config(CONFIG_PATH)


@pytest.fixture(scope="module")
def trained_artifacts(config):
    """Prepare a small trained Random Forest for evaluation tests."""
    df = load_data(DATA_PATH).sample(n=SAMPLE_SIZE, random_state=42)
    proc = Preprocessor(config)
    X, y = proc.fit_transform(df)
    splitter = DataSplitter(config)
    X_tr, y_tr, X_val, y_val, X_te, y_te = splitter.split(X, y)

    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X_tr, y_tr)

    y_pred = model.predict(X_te)
    y_proba = model.predict_proba(X_te)

    return {
        "model": model,
        "X_tr": X_tr, "y_tr": y_tr,
        "X_te": X_te, "y_te": y_te,
        "y_pred": y_pred, "y_proba": y_proba,
    }


# ── Metrics tests ───────────────────────────────────────────────


class TestComputeMetrics:
    def test_returns_accuracy(self, trained_artifacts):
        m = compute_metrics(trained_artifacts["y_te"], trained_artifacts["y_pred"])
        assert 0.0 <= m["accuracy"] <= 1.0

    def test_returns_macro_scores(self, trained_artifacts):
        m = compute_metrics(trained_artifacts["y_te"], trained_artifacts["y_pred"])
        for key in ("precision_macro", "recall_macro", "f1_macro"):
            assert key in m
            assert 0.0 <= m[key] <= 1.0

    def test_per_class_has_three_entries(self, trained_artifacts):
        m = compute_metrics(trained_artifacts["y_te"], trained_artifacts["y_pred"])
        assert len(m["precision_per_class"]) == 3
        assert len(m["recall_per_class"]) == 3
        assert len(m["f1_per_class"]) == 3

    def test_confusion_matrix_shape(self, trained_artifacts):
        m = compute_metrics(trained_artifacts["y_te"], trained_artifacts["y_pred"])
        cm = np.array(m["confusion_matrix"])
        assert cm.shape == (3, 3)

    def test_normalized_confusion_matrix_rows_sum_to_one(self, trained_artifacts):
        m = compute_metrics(trained_artifacts["y_te"], trained_artifacts["y_pred"])
        cm_norm = np.array(m["confusion_matrix_normalized"])
        row_sums = cm_norm.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=0.01)

    def test_classification_report_present(self, trained_artifacts):
        m = compute_metrics(trained_artifacts["y_te"], trained_artifacts["y_pred"])
        report = m["classification_report"]
        assert "low_risk" in report
        assert "moderate_risk" in report
        assert "high_risk" in report

    def test_roc_auc_with_proba(self, trained_artifacts):
        m = compute_metrics(
            trained_artifacts["y_te"],
            trained_artifacts["y_pred"],
            y_proba=trained_artifacts["y_proba"],
        )
        assert "roc_auc_macro" in m
        assert 0.0 <= m["roc_auc_macro"] <= 1.0

    def test_roc_auc_per_class(self, trained_artifacts):
        m = compute_metrics(
            trained_artifacts["y_te"],
            trained_artifacts["y_pred"],
            y_proba=trained_artifacts["y_proba"],
        )
        assert len(m["roc_auc_per_class"]) == 3

    def test_no_roc_auc_without_proba(self, trained_artifacts):
        m = compute_metrics(trained_artifacts["y_te"], trained_artifacts["y_pred"])
        assert "roc_auc_macro" not in m


# ── Cross-validation tests ──────────────────────────────────────


class TestCrossValidate:
    def test_returns_correct_fold_count(self, trained_artifacts):
        result = cross_validate(
            trained_artifacts["model"],
            trained_artifacts["X_tr"],
            trained_artifacts["y_tr"],
            n_folds=3,
        )
        assert result["n_folds"] == 3
        assert len(result["fold_scores"]) == 3

    def test_mean_in_range(self, trained_artifacts):
        result = cross_validate(
            trained_artifacts["model"],
            trained_artifacts["X_tr"],
            trained_artifacts["y_tr"],
            n_folds=3,
        )
        assert 0.0 <= result["mean"] <= 1.0

    def test_std_non_negative(self, trained_artifacts):
        result = cross_validate(
            trained_artifacts["model"],
            trained_artifacts["X_tr"],
            trained_artifacts["y_tr"],
            n_folds=3,
        )
        assert result["std"] >= 0.0


# ── Save / Load metrics tests ──────────────────────────────────


class TestSaveLoadMetrics:
    def test_save_creates_file(self, trained_artifacts, tmp_path):
        m = compute_metrics(trained_artifacts["y_te"], trained_artifacts["y_pred"])
        path = save_metrics(m, str(tmp_path), model_name="random_forest")
        assert path.exists()
        assert path.name == "random_forest_metrics.json"

    def test_roundtrip(self, trained_artifacts, tmp_path):
        m = compute_metrics(trained_artifacts["y_te"], trained_artifacts["y_pred"])
        path = save_metrics(m, str(tmp_path), model_name="random_forest")
        loaded = load_metrics(str(path))
        assert loaded["accuracy"] == pytest.approx(m["accuracy"])
        assert loaded["confusion_matrix"] == m["confusion_matrix"]

    def test_json_is_valid(self, trained_artifacts, tmp_path):
        m = compute_metrics(trained_artifacts["y_te"], trained_artifacts["y_pred"])
        path = save_metrics(m, str(tmp_path), model_name="random_forest")
        with open(path) as f:
            data = json.load(f)
        assert isinstance(data, dict)


# ── Feature importance tests ────────────────────────────────────


class TestFeatureImportance:
    def test_returns_dataframe(self, trained_artifacts):
        imp = compute_importance(
            trained_artifacts["model"],
            trained_artifacts["X_te"],
            trained_artifacts["y_te"],
            n_repeats=5,
        )
        assert isinstance(imp, pd.DataFrame)

    def test_has_correct_columns(self, trained_artifacts):
        imp = compute_importance(
            trained_artifacts["model"],
            trained_artifacts["X_te"],
            trained_artifacts["y_te"],
            n_repeats=5,
        )
        assert set(imp.columns) == {"feature", "importance_mean", "importance_std"}

    def test_row_count_matches_features(self, trained_artifacts):
        imp = compute_importance(
            trained_artifacts["model"],
            trained_artifacts["X_te"],
            trained_artifacts["y_te"],
            n_repeats=5,
        )
        assert len(imp) == trained_artifacts["X_te"].shape[1]

    def test_sorted_descending(self, trained_artifacts):
        imp = compute_importance(
            trained_artifacts["model"],
            trained_artifacts["X_te"],
            trained_artifacts["y_te"],
            n_repeats=5,
        )
        values = imp["importance_mean"].tolist()
        assert values == sorted(values, reverse=True)

    def test_std_non_negative(self, trained_artifacts):
        imp = compute_importance(
            trained_artifacts["model"],
            trained_artifacts["X_te"],
            trained_artifacts["y_te"],
            n_repeats=5,
        )
        assert (imp["importance_std"] >= 0).all()


class TestCompareImportance:
    def test_compare_two_models(self, trained_artifacts):
        model = trained_artifacts["model"]
        merged = compare_importance(
            {"model_a": model, "model_b": model},
            trained_artifacts["X_te"],
            trained_artifacts["y_te"],
            n_repeats=5,
        )
        assert "model_a_importance" in merged.columns
        assert "model_b_importance" in merged.columns
        assert "avg_importance" in merged.columns
        assert len(merged) == trained_artifacts["X_te"].shape[1]
