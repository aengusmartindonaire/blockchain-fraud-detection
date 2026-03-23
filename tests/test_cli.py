"""Tests for the CLI entry point using Click's test runner."""

from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from cli import main


@pytest.fixture
def runner():
    return CliRunner()


class TestCliTrain:
    def test_train_random_forest(self, runner, tmp_path):
        result = runner.invoke(main, ["train", "--model", "random_forest"])
        assert result.exit_code == 0
        assert "best_score" in result.output

    def test_train_unknown_model(self, runner):
        result = runner.invoke(main, ["train", "--model", "knn"])
        assert result.exit_code != 0

    def test_train_missing_model_flag(self, runner):
        result = runner.invoke(main, ["train"])
        assert result.exit_code != 0


class TestCliEvaluate:
    def test_evaluate_after_train(self, runner):
        # Train first, then evaluate
        runner.invoke(main, ["train", "--model", "random_forest"])
        result = runner.invoke(main, ["evaluate", "--model", "random_forest"])
        assert result.exit_code == 0
        assert "Accuracy" in result.output

    def test_evaluate_untrained_model(self, runner):
        # mlp may not be trained yet — should show error message
        result = runner.invoke(main, ["evaluate", "--model", "mlp"])
        # Should not crash (exit_code 0) but print an error message
        assert "no saved model found" in result.output or result.exit_code == 0


class TestCliPredict:
    def test_predict_to_stdout(self, runner, tmp_path):
        # Train first
        runner.invoke(main, ["train", "--model", "random_forest"])

        # Create small input CSV
        input_path = tmp_path / "input.csv"
        df = pd.read_csv("data/raw/fraud_data.csv").head(3)
        df.to_csv(input_path, index=False)

        result = runner.invoke(main, ["predict", "--model", "random_forest", "--input", str(input_path)])
        assert result.exit_code == 0
        assert "low_risk" in result.output or "moderate_risk" in result.output or "high_risk" in result.output

    def test_predict_to_file(self, runner, tmp_path):
        runner.invoke(main, ["train", "--model", "random_forest"])

        input_path = tmp_path / "input.csv"
        output_path = tmp_path / "output.csv"
        df = pd.read_csv("data/raw/fraud_data.csv").head(3)
        df.to_csv(input_path, index=False)

        result = runner.invoke(main, [
            "predict", "--model", "random_forest",
            "--input", str(input_path),
            "--output", str(output_path),
        ])
        assert result.exit_code == 0
        assert output_path.exists()
        out_df = pd.read_csv(output_path)
        assert "predicted_risk" in out_df.columns


class TestCliVisualize:
    def test_visualize_distributions_only(self, runner):
        result = runner.invoke(main, ["visualize", "--type", "distributions"])
        assert result.exit_code == 0
        assert "saved to" in result.output.lower() or "Plots" in result.output

    def test_visualize_invalid_type(self, runner):
        result = runner.invoke(main, ["visualize", "--type", "nonexistent"])
        assert result.exit_code != 0


class TestCliHelp:
    def test_main_help(self, runner):
        result = runner.invoke(main, ["--help"])
        assert result.exit_code == 0
        assert "Blockchain Fraud Detection" in result.output

    def test_train_help(self, runner):
        result = runner.invoke(main, ["train", "--help"])
        assert result.exit_code == 0
        assert "--model" in result.output
