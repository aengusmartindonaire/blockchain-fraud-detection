"""Tests for model training, prediction, tuning, save/load, and registry."""

import numpy as np
import pandas as pd
import pytest

from src.data.loader import load_config, load_data
from src.data.preprocessing import Preprocessor
from src.data.splitter import DataSplitter
from src.models import registry
from src.models.base import BaseModel


CONFIG_PATH = "config/default.yaml"
DATA_PATH = "data/raw/fraud_data.csv"

# Use a small subset for fast tests
SAMPLE_SIZE = 2000


@pytest.fixture(scope="module")
def config():
    return load_config(CONFIG_PATH)


@pytest.fixture(scope="module")
def split_data(config):
    """Load, preprocess, and split a small sample of the dataset."""
    df = load_data(DATA_PATH).sample(n=SAMPLE_SIZE, random_state=42)
    proc = Preprocessor(config)
    X, y = proc.fit_transform(df)
    splitter = DataSplitter(config)
    return splitter.split(X, y)


# ── Registry tests ──────────────────────────────────────────────


class TestRegistry:
    def test_list_models(self):
        names = registry.list_models()
        assert set(names) == {"catboost", "lightgbm", "logistic_regression", "mlp", "random_forest", "stacking", "xgboost"}

    def test_get_valid_model(self, config):
        model = registry.get("random_forest", config)
        assert isinstance(model, BaseModel)
        assert model.name == "random_forest"

    def test_get_unknown_raises(self, config):
        with pytest.raises(KeyError, match="Unknown model"):
            registry.get("knn", config)

    def test_all_models_instantiate(self, config):
        for name in registry.list_models():
            model = registry.get(name, config)
            assert model.name == name


# ── Per-model tests (parametrized) ──────────────────────────────


@pytest.fixture(params=registry.list_models())
def model_name(request):
    return request.param


class TestModelTrainPredict:
    def test_train_and_predict(self, config, split_data, model_name):
        X_tr, y_tr, X_val, y_val, X_te, y_te = split_data
        model = registry.get(model_name, config)
        model.train(X_tr, y_tr)
        preds = model.predict(X_te)

        assert len(preds) == len(X_te)
        assert set(preds).issubset({0, 1, 2})

    def test_predict_proba_shape(self, config, split_data, model_name):
        X_tr, y_tr, X_val, y_val, X_te, y_te = split_data
        model = registry.get(model_name, config)
        model.train(X_tr, y_tr)
        proba = model.predict_proba(X_te)

        assert proba.shape == (len(X_te), 3)
        # Each row should sum to ~1
        row_sums = proba.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=0.01)

    def test_predict_before_train_raises(self, config, split_data, model_name):
        X_tr, y_tr, X_val, y_val, X_te, y_te = split_data
        model = registry.get(model_name, config)
        with pytest.raises(RuntimeError, match="not been trained"):
            model.predict(X_te)


class TestModelTune:
    def test_tune_returns_results(self, config, split_data, model_name):
        X_tr, y_tr, X_val, y_val, X_te, y_te = split_data
        model = registry.get(model_name, config)
        result = model.tune(X_tr, y_tr, X_val, y_val)

        assert "best_params" in result
        assert "best_score" in result
        assert "results" in result
        assert isinstance(result["results"], list)
        assert len(result["results"]) > 0
        assert 0.0 <= result["best_score"] <= 1.0

    def test_tune_sets_best_params(self, config, split_data, model_name):
        X_tr, y_tr, X_val, y_val, X_te, y_te = split_data
        model = registry.get(model_name, config)
        model.tune(X_tr, y_tr, X_val, y_val)

        assert model.best_params is not None
        assert isinstance(model.best_params, dict)

    def test_model_usable_after_tune(self, config, split_data, model_name):
        X_tr, y_tr, X_val, y_val, X_te, y_te = split_data
        model = registry.get(model_name, config)
        model.tune(X_tr, y_tr, X_val, y_val)
        preds = model.predict(X_te)
        assert len(preds) == len(X_te)


class TestModelSaveLoad:
    def test_save_and_load_roundtrip(self, config, split_data, model_name, tmp_path):
        X_tr, y_tr, X_val, y_val, X_te, y_te = split_data
        model = registry.get(model_name, config)
        model.train(X_tr, y_tr)
        preds_before = model.predict(X_te)

        model.save(str(tmp_path))

        model2 = registry.get(model_name, config)
        model2.load(str(tmp_path))
        preds_after = model2.predict(X_te)

        np.testing.assert_array_equal(preds_before, preds_after)

    def test_load_missing_file_raises(self, config, tmp_path, model_name):
        model = registry.get(model_name, config)
        with pytest.raises(FileNotFoundError):
            model.load(str(tmp_path / "nonexistent"))
