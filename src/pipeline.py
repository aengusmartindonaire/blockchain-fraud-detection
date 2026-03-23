"""End-to-end pipeline orchestrator."""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.data.loader import load_config, load_data
from src.data.preprocessing import Preprocessor
from src.data.splitter import DataSplitter
from src.evaluation.importance import compare_importance, compute_importance
from src.evaluation.metrics import compute_metrics, cross_validate, save_metrics
from src.models import registry
from src.models.base import BaseModel
from src.visualization.distributions import plot_class_bar, plot_class_comparison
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

logger = logging.getLogger(__name__)

# Maps model name → (tuning param for x-axis, whether to log-scale)
_TUNING_PARAM = {
    "logistic_regression": ("C", True),
    "random_forest": ("n_estimators", False),
    "xgboost": ("n_estimators", False),
    "lightgbm": ("n_estimators", False),
    "catboost": ("iterations", False),
    "mlp": ("learning_rate_init", True),
}


class Pipeline:
    """Orchestrates load → preprocess → split → train → evaluate → visualize.

    Typical usage::

        pipe = Pipeline("config/default.yaml")
        pipe.prepare_data()
        pipe.train("knn")          # or pipe.train_all()
        pipe.evaluate("knn")
        pipe.visualize_all()
    """

    def __init__(self, config_path: str = "config/default.yaml"):
        self.config = load_config(config_path)
        self.preprocessor = Preprocessor(self.config)
        self.splitter = DataSplitter(self.config)

        self._models: dict[str, BaseModel] = {}
        self._tuning_results: dict[str, list[dict]] = {}
        self._metrics: dict[str, dict] = {}

        # Data splits (populated by prepare_data)
        self.X_train: Optional[pd.DataFrame] = None
        self.y_train: Optional[pd.Series] = None
        self.y_train_before_smote: Optional[pd.Series] = None
        self.X_val: Optional[pd.DataFrame] = None
        self.y_val: Optional[pd.Series] = None
        self.X_test: Optional[pd.DataFrame] = None
        self.y_test: Optional[pd.Series] = None

        # For feature boxplots (unscaled features + target before split)
        self._X_full: Optional[pd.DataFrame] = None
        self._y_full: Optional[pd.Series] = None

    def prepare_data(self) -> None:
        """Load, preprocess, and split the dataset."""
        raw_path = self.config["data"]["raw_path"]
        df = load_data(raw_path)

        self._X_full, self._y_full = self.preprocessor.fit_transform(df)

        X_tr, y_tr, X_val, y_val, X_te, y_te = self.splitter.split(
            self._X_full, self._y_full
        )

        # Stash the pre-SMOTE training target for distribution plots
        # splitter already applied SMOTE, so we reconstruct from the raw split
        raw_splitter = DataSplitter(self.config)
        raw_splitter.smote_enabled = False
        _, y_raw_train, _, _, _, _ = raw_splitter.split(self._X_full, self._y_full)
        self.y_train_before_smote = y_raw_train

        self.X_train, self.y_train = X_tr, y_tr
        self.X_val, self.y_val = X_val, y_val
        self.X_test, self.y_test = X_te, y_te

        # Save preprocessor artifacts for inference
        self.preprocessor.save(self.config["outputs"]["models_dir"])
        logger.info("Data prepared: train=%d, val=%d, test=%d", len(X_tr), len(X_val), len(X_te))

    def train(self, model_name: str) -> dict:
        """Tune and train a single model. Returns tuning results."""
        self._check_data()
        model = registry.get(model_name, self.config)
        result = model.tune(self.X_train, self.y_train, self.X_val, self.y_val)
        model.save(self.config["outputs"]["models_dir"])

        self._models[model_name] = model
        self._tuning_results[model_name] = result["results"]

        logger.info(
            "Trained %s — best params: %s, val accuracy: %.4f",
            model_name, result["best_params"], result["best_score"],
        )
        return result

    def train_all(self) -> dict[str, dict]:
        """Train all registered models. Returns {name: tuning_result}."""
        results = {}
        for name in registry.list_models():
            results[name] = self.train(name)
        return results

    def evaluate(self, model_name: str) -> dict:
        """Evaluate a trained model on the test set. Returns metrics dict."""
        self._check_data()
        model = self._get_trained_model(model_name)

        y_pred = model.predict(self.X_test)
        y_proba = model.predict_proba(self.X_test)
        metrics = compute_metrics(self.y_test, y_pred, y_proba)

        # Cross-validation on the full training data
        cv_cfg = self.config.get("evaluation", {}).get("cross_validation", {})
        cv_result = cross_validate(
            model.model, self.X_train, self.y_train,
            n_folds=cv_cfg.get("n_folds", 5),
        )
        metrics["cross_validation"] = cv_result

        # Feature importance
        imp_cfg = self.config.get("evaluation", {}).get("permutation_importance", {})
        importance = compute_importance(
            model.model, self.X_test, self.y_test,
            n_repeats=imp_cfg.get("n_repeats", 30),
            random_state=imp_cfg.get("random_state", 42),
        )
        metrics["feature_importance"] = importance.to_dict(orient="records")

        self._metrics[model_name] = metrics
        save_metrics(metrics, self.config["outputs"]["reports_dir"], model_name)

        logger.info(
            "Evaluated %s — accuracy: %.4f, F1 macro: %.4f",
            model_name, metrics["accuracy"], metrics["f1_macro"],
        )
        return metrics

    def evaluate_all(self) -> dict[str, dict]:
        """Evaluate all trained models."""
        results = {}
        for name in self._models:
            results[name] = self.evaluate(name)
        return results

    def predict(self, model_name: str, input_path: str) -> pd.DataFrame:
        """Run inference on new data from a CSV file.

        Args:
            model_name: Name of the trained model to use.
            input_path: Path to a CSV file with the same schema as the training data.

        Returns:
            DataFrame with original data plus ``predicted_risk`` and
            per-class probability columns.
        """
        model = self._get_trained_model(model_name)

        df = pd.read_csv(input_path)
        X, _ = self.preprocessor.transform(df)
        preds = model.predict(X)
        proba = model.predict_proba(X)

        label_map = {v: k for k, v in self.config["data"]["target_labels"].items()}
        df["predicted_risk"] = [label_map.get(p, p) for p in preds]
        for i, name in enumerate(["prob_low_risk", "prob_moderate_risk", "prob_high_risk"]):
            df[name] = proba[:, i] if i < proba.shape[1] else 0.0

        return df

    def visualize_distributions(self) -> None:
        """Generate class distribution plots."""
        self._check_data()
        fig_dir = self.config["outputs"]["figures_dir"]

        plot_class_bar(
            self.y_train_before_smote,
            title="Training Set — Before SMOTE",
            output_path=f"{fig_dir}/class_distribution_before_smote.png",
            config=self.config,
        )
        plot_class_comparison(
            self.y_train_before_smote, self.y_train,
            output_path=f"{fig_dir}/class_distribution_comparison.png",
            config=self.config,
        )
        logger.info("Distribution plots saved to %s", fig_dir)

    def visualize_tuning(self) -> None:
        """Generate tuning curves for all trained models."""
        fig_dir = self.config["outputs"]["figures_dir"]

        for name, results in self._tuning_results.items():
            param_name, log_scale = _TUNING_PARAM.get(name, (None, False))
            if param_name is None:
                continue
            plot_tuning_curve(
                results, param_name,
                model_name=name,
                log_scale=log_scale,
                output_path=f"{fig_dir}/tuning_{name}.png",
                config=self.config,
            )
        logger.info("Tuning curves saved to %s", fig_dir)

    def visualize_evaluation(self) -> None:
        """Generate confusion matrices, ROC curves, and metric comparison."""
        self._check_data()
        fig_dir = self.config["outputs"]["figures_dir"]

        for name in self._metrics:
            m = self._metrics[name]
            model = self._models[name]

            plot_confusion_matrix(
                m["confusion_matrix"],
                title=f"{name} — Confusion Matrix",
                output_path=f"{fig_dir}/confusion_matrix_{name}.png",
                config=self.config,
            )
            plot_confusion_matrix(
                m["confusion_matrix_normalized"],
                title=f"{name} — Normalized Confusion Matrix",
                normalize=True,
                output_path=f"{fig_dir}/confusion_matrix_normalized_{name}.png",
                config=self.config,
            )

            y_proba = model.predict_proba(self.X_test)
            plot_roc_curves(
                self.y_test, y_proba,
                model_name=name,
                output_path=f"{fig_dir}/roc_curves_{name}.png",
                config=self.config,
            )

        if len(self._metrics) > 1:
            plot_metric_comparison(
                self._metrics,
                output_path=f"{fig_dir}/model_comparison.png",
                config=self.config,
            )
        logger.info("Evaluation plots saved to %s", fig_dir)

    def visualize_features(self) -> None:
        """Generate feature importance and box plots."""
        self._check_data()
        fig_dir = self.config["outputs"]["figures_dir"]

        # Per-model importance
        for name in self._metrics:
            if "feature_importance" not in self._metrics[name]:
                continue
            imp_df = pd.DataFrame(self._metrics[name]["feature_importance"])
            plot_feature_importance(
                imp_df, model_name=name,
                output_path=f"{fig_dir}/feature_importance_{name}.png",
                config=self.config,
            )

        # Cross-model comparison
        if len(self._models) > 1:
            trained_sklearn = {n: m.model for n, m in self._models.items()}
            imp_cfg = self.config.get("evaluation", {}).get("permutation_importance", {})
            merged = compare_importance(
                trained_sklearn, self.X_test, self.y_test,
                n_repeats=imp_cfg.get("n_repeats", 30),
                random_state=imp_cfg.get("random_state", 42),
            )
            plot_importance_comparison(
                merged,
                output_path=f"{fig_dir}/feature_importance_comparison.png",
                config=self.config,
            )

        # Box plots for top features
        plot_feature_boxplots(
            self._X_full, self._y_full,
            features=["session_duration", "login_frequency"],
            output_path=f"{fig_dir}/feature_boxplots.png",
            config=self.config,
        )
        logger.info("Feature plots saved to %s", fig_dir)

    def visualize_all(self) -> None:
        """Generate all visualizations."""
        self.visualize_distributions()
        if self._tuning_results:
            self.visualize_tuning()
        if self._metrics:
            self.visualize_evaluation()
            self.visualize_features()

    def _check_data(self) -> None:
        if self.X_train is None:
            raise RuntimeError("Data not prepared. Call prepare_data() first.")

    def _get_trained_model(self, name: str) -> BaseModel:
        if name in self._models:
            return self._models[name]
        # Try loading from disk
        model = registry.get(name, self.config)
        model.load(self.config["outputs"]["models_dir"])
        self._models[name] = model
        return model
