"""Tests for preprocessing and splitting."""

import pandas as pd
import pytest

from src.data.loader import load_data, load_config
from src.data.preprocessing import Preprocessor
from src.data.splitter import DataSplitter


DATA_PATH = "data/raw/fraud_data.csv"
CONFIG_PATH = "config/default.yaml"


@pytest.fixture
def config():
    return load_config(CONFIG_PATH)


@pytest.fixture
def raw_df():
    return load_data(DATA_PATH)


@pytest.fixture
def preprocessed(config, raw_df):
    proc = Preprocessor(config)
    X, y = proc.fit_transform(raw_df)
    return proc, X, y


class TestPreprocessor:
    def test_drops_identifier_columns(self, preprocessed):
        _, X, _ = preprocessed
        dropped = {"sending_address", "receiving_address", "ip_prefix", "timestamp"}
        assert dropped.isdisjoint(set(X.columns))

    def test_target_not_in_features(self, preprocessed):
        _, X, _ = preprocessed
        assert "anomaly" not in X.columns

    def test_target_encoded_correctly(self, preprocessed):
        _, _, y = preprocessed
        assert set(y.unique()) == {0, 1, 2}

    def test_categoricals_are_numeric(self, config, preprocessed):
        _, X, _ = preprocessed
        for col in config["data"]["categorical_columns"]:
            assert pd.api.types.is_numeric_dtype(X[col]), f"{col} should be numeric after encoding"

    def test_scaled_columns_in_range(self, config, preprocessed):
        _, X, _ = preprocessed
        for col in config["data"]["scale_columns"]:
            if col in X.columns:
                assert X[col].min() >= -0.01, f"{col} min below 0"
                assert X[col].max() <= 1.01, f"{col} max above 1"

    def test_feature_count(self, preprocessed):
        _, X, _ = preprocessed
        # 14 original - 6 dropped (identifiers + leaking) - 1 target = 7 features
        assert X.shape[1] == 7

    def test_row_count_preserved(self, raw_df, preprocessed):
        _, X, y = preprocessed
        assert len(X) == len(raw_df)
        assert len(y) == len(raw_df)

    def test_save_and_load(self, config, raw_df, tmp_path):
        proc = Preprocessor(config)
        X_orig, y_orig = proc.fit_transform(raw_df)

        proc.save(str(tmp_path))

        proc2 = Preprocessor(config)
        proc2.load(str(tmp_path))
        X_loaded, y_loaded = proc2.transform(raw_df)

        pd.testing.assert_frame_equal(X_orig, X_loaded)

    def test_transform_before_fit_raises(self, config, raw_df):
        proc = Preprocessor(config)
        with pytest.raises(RuntimeError, match="not been fitted"):
            proc.transform(raw_df)


class TestDataSplitter:
    def test_split_sizes(self, config, preprocessed):
        _, X, y = preprocessed
        splitter = DataSplitter(config)
        X_tr, y_tr, X_val, y_val, X_te, y_te = splitter.split(X, y)

        total = len(X)
        # Before SMOTE, train should be ~70% of original
        # After SMOTE, train grows. Val + test should still sum to ~30%.
        assert len(X_val) + len(X_te) == pytest.approx(total * 0.30, abs=50)

    def test_val_test_roughly_equal(self, config, preprocessed):
        _, X, y = preprocessed
        splitter = DataSplitter(config)
        _, _, X_val, _, X_te, _ = splitter.split(X, y)

        assert len(X_val) == pytest.approx(len(X_te), abs=50)

    def test_smote_balances_training(self, config, preprocessed):
        _, X, y = preprocessed
        splitter = DataSplitter(config)
        _, y_tr, _, _, _, _ = splitter.split(X, y)

        counts = y_tr.value_counts()
        # After SMOTE with 'not majority', minority classes match majority
        assert counts.min() == counts.max()

    def test_no_data_leakage(self, config, preprocessed):
        _, X, y = preprocessed
        X = X.reset_index(drop=True)
        y = y.reset_index(drop=True)
        splitter = DataSplitter(config)
        X_tr, _, X_val, _, X_te, _ = splitter.split(X, y)

        # Val and test indices should not overlap
        val_idx = set(X_val.index)
        test_idx = set(X_te.index)
        assert val_idx.isdisjoint(test_idx), "Val and test sets overlap"
