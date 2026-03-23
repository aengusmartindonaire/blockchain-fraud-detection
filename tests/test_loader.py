"""Tests for data loading and validation."""

import pandas as pd
import pytest

from src.data.loader import load_data, load_config, EXPECTED_COLUMNS


DATA_PATH = "data/raw/fraud_data.csv"


class TestLoadConfig:
    def test_loads_yaml(self):
        config = load_config("config/default.yaml")
        assert "data" in config
        assert "splitting" in config
        assert "models" in config

    def test_missing_config_raises(self):
        with pytest.raises(FileNotFoundError):
            load_config("config/nonexistent.yaml")


class TestLoadData:
    def test_loads_successfully(self):
        df = load_data(DATA_PATH)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 78600

    def test_all_expected_columns_present(self):
        df = load_data(DATA_PATH)
        for col in EXPECTED_COLUMNS:
            assert col in df.columns, f"Missing column: {col}"

    def test_column_count(self):
        df = load_data(DATA_PATH)
        assert len(df.columns) == 14

    def test_target_has_three_classes(self):
        df = load_data(DATA_PATH)
        classes = set(df["anomaly"].unique())
        assert classes == {"low_risk", "moderate_risk", "high_risk"}

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            load_data("data/raw/nonexistent.csv")

    def test_no_missing_values(self):
        df = load_data(DATA_PATH)
        assert df.isnull().sum().sum() == 0

    def test_validates_schema_with_missing_cols(self, tmp_path):
        bad_csv = tmp_path / "bad.csv"
        pd.DataFrame({"col_a": [1], "col_b": [2]}).to_csv(bad_csv, index=False)
        with pytest.raises(ValueError, match="Missing required columns"):
            load_data(str(bad_csv))
