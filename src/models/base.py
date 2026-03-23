"""Abstract base class for all fraud detection models."""

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

logger = logging.getLogger(__name__)


class BaseModel(ABC):
    """Interface that every model in the pipeline must implement.

    Subclasses define ``_create_model`` and ``_get_param_grid`` to plug in
    a specific sklearn estimator and its tuning grid.  Everything else —
    training, prediction, tuning loop, serialization — is handled here.
    """

    name: str = "base"

    def __init__(self, config: dict):
        self.config = config
        self.model: Any = None
        self.best_params: Optional[dict] = None
        self._is_trained = False

    @abstractmethod
    def _create_model(self, **params) -> Any:
        """Return a fresh sklearn estimator with the given params."""

    @abstractmethod
    def _get_param_grid(self) -> dict[str, list]:
        """Return the hyperparameter grid from config."""

    def train(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Train the model on the provided data."""
        if self.model is None:
            self.model = self._create_model()
        self.model.fit(X, y)
        self._is_trained = True
        logger.info("[%s] Trained on %d samples", self.name, len(X))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return class predictions."""
        self._check_trained()
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return class probability estimates.

        Falls back to dummy one-hot probabilities if the underlying
        estimator does not support ``predict_proba``.
        """
        self._check_trained()
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)
        # Fallback: one-hot from predictions
        preds = self.predict(X)
        n_classes = len(np.unique(preds))
        proba = np.zeros((len(preds), n_classes))
        for i, p in enumerate(preds):
            proba[i, int(p)] = 1.0
        return proba

    def tune(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> dict:
        """Grid-search over the parameter grid using the validation set.

        Returns a dict with ``best_params``, ``best_score``, and ``results``
        (list of all param combos and their scores).
        """
        param_grid = self._get_param_grid()
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())

        best_score = -1.0
        best_params: dict = {}
        results: list[dict] = []

        for combo in _iter_grid(param_names, param_values):
            model = self._create_model(**combo)
            model.fit(X_train, y_train)

            train_acc = accuracy_score(y_train, model.predict(X_train))
            val_acc = accuracy_score(y_val, model.predict(X_val))

            results.append({
                "params": combo.copy(),
                "train_accuracy": round(train_acc, 5),
                "val_accuracy": round(val_acc, 5),
            })

            if val_acc > best_score:
                best_score = val_acc
                best_params = combo.copy()
                self.model = model

        self.best_params = best_params
        self._is_trained = True
        logger.info(
            "[%s] Tuning complete — best val accuracy: %.4f, params: %s",
            self.name, best_score, best_params,
        )

        return {
            "best_params": best_params,
            "best_score": round(best_score, 5),
            "results": results,
        }

    def save(self, directory: str) -> Path:
        """Serialize the trained model to disk."""
        self._check_trained()
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{self.name}.joblib"
        joblib.dump({
            "model": self.model,
            "best_params": self.best_params,
            "name": self.name,
        }, path)
        logger.info("[%s] Saved to %s", self.name, path)
        return path

    def load(self, directory: str) -> None:
        """Load a previously saved model from disk."""
        path = Path(directory) / f"{self.name}.joblib"
        if not path.exists():
            raise FileNotFoundError(f"No saved model at {path}")
        data = joblib.load(path)
        self.model = data["model"]
        self.best_params = data["best_params"]
        self._is_trained = True
        logger.info("[%s] Loaded from %s", self.name, path)

    def _check_trained(self) -> None:
        if not self._is_trained:
            raise RuntimeError(f"[{self.name}] Model has not been trained. Call train() or tune() first.")


def _iter_grid(names: list[str], values: list[list]) -> list[dict]:
    """Cartesian product of parameter lists, returned as list of dicts."""
    if not names:
        return [{}]
    combos = [{}]
    for name, vals in zip(names, values):
        combos = [{**c, name: v} for c in combos for v in vals]
    return combos
