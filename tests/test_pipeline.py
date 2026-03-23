"""Tests for the end-to-end pipeline orchestrator."""

import json
from pathlib import Path

import pandas as pd
import pytest

from src.data.loader import load_config
from src.pipeline import Pipeline


CONFIG_PATH = "config/default.yaml"


@pytest.fixture(scope="module")
def config():
    return load_config(CONFIG_PATH)


@pytest.fixture
def pipe_with_data(tmp_path, config):
    """Pipeline pointed at temp output dirs so tests don't pollute real outputs."""
    config["outputs"]["models_dir"] = str(tmp_path / "models")
    config["outputs"]["figures_dir"] = str(tmp_path / "figures")
    config["outputs"]["reports_dir"] = str(tmp_path / "reports")

    pipe = Pipeline.__new__(Pipeline)
    pipe.config = config
    from src.data.preprocessing import Preprocessor
    from src.data.splitter import DataSplitter

    pipe.preprocessor = Preprocessor(config)
    pipe.splitter = DataSplitter(config)
    pipe._models = {}
    pipe._tuning_results = {}
    pipe._metrics = {}
    pipe.X_train = None
    pipe.y_train = None
    pipe.y_train_before_smote = None
    pipe.X_val = None
    pipe.y_val = None
    pipe.X_test = None
    pipe.y_test = None
    pipe._X_full = None
    pipe._y_full = None

    pipe.prepare_data()
    return pipe, tmp_path


class TestPipelinePrepareData:
    def test_splits_populated(self, pipe_with_data):
        pipe, _ = pipe_with_data
        assert pipe.X_train is not None
        assert pipe.X_test is not None
        assert len(pipe.X_train) > 0

    def test_preprocessor_saved(self, pipe_with_data):
        pipe, tmp_path = pipe_with_data
        assert (tmp_path / "models" / "encoders.joblib").exists()
        assert (tmp_path / "models" / "scaler.joblib").exists()


class TestPipelineTrain:
    def test_train_single_model(self, pipe_with_data):
        pipe, tmp_path = pipe_with_data
        result = pipe.train("random_forest")
        assert "best_params" in result
        assert "best_score" in result
        assert (tmp_path / "models" / "random_forest.joblib").exists()

    def test_train_all(self, pipe_with_data):
        pipe, _ = pipe_with_data
        results = pipe.train_all()
        assert len(results) == 7
        for name in ("catboost", "lightgbm", "logistic_regression", "mlp", "random_forest", "stacking", "xgboost"):
            assert name in results


class TestPipelineEvaluate:
    def test_evaluate_returns_metrics(self, pipe_with_data):
        pipe, _ = pipe_with_data
        pipe.train("random_forest")
        m = pipe.evaluate("random_forest")
        assert "accuracy" in m
        assert "f1_macro" in m
        assert "confusion_matrix" in m
        assert "cross_validation" in m
        assert "feature_importance" in m

    def test_evaluate_saves_json(self, pipe_with_data):
        pipe, tmp_path = pipe_with_data
        pipe.train("random_forest")
        pipe.evaluate("random_forest")
        path = tmp_path / "reports" / "random_forest_metrics.json"
        assert path.exists()
        with open(path) as f:
            data = json.load(f)
        assert data["accuracy"] > 0


class TestPipelinePredict:
    def test_predict_returns_dataframe(self, pipe_with_data):
        pipe, tmp_path = pipe_with_data
        pipe.train("random_forest")

        # Use first 5 rows of real data as "new" input
        input_path = tmp_path / "new_data.csv"
        raw = pd.read_csv(pipe.config["data"]["raw_path"]).head(5)
        raw.to_csv(input_path, index=False)

        result = pipe.predict("random_forest", str(input_path))
        assert "predicted_risk" in result.columns
        assert "prob_low_risk" in result.columns
        assert len(result) == 5
        assert set(result["predicted_risk"]).issubset({"low_risk", "moderate_risk", "high_risk"})


class TestPipelineVisualize:
    def test_visualize_distributions(self, pipe_with_data):
        pipe, tmp_path = pipe_with_data
        pipe.visualize_distributions()
        assert (tmp_path / "figures" / "class_distribution_before_smote.png").exists()
        assert (tmp_path / "figures" / "class_distribution_comparison.png").exists()

    def test_visualize_all_with_trained_model(self, pipe_with_data):
        pipe, tmp_path = pipe_with_data
        pipe.train("random_forest")
        pipe.evaluate("random_forest")
        pipe.visualize_all()

        figures = list((tmp_path / "figures").glob("*.png"))
        # Should have: 2 distribution + 1 tuning + 2 CM + 1 ROC + 1 importance + 1 boxplot = 8
        assert len(figures) >= 7
