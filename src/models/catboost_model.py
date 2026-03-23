"""CatBoost gradient boosting classifier."""

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from src.models.base import BaseModel


class CatBoostModel(BaseModel):
    """CatBoost with grid search over learning_rate, depth, and iterations."""

    name = "catboost"

    def _create_model(self, **params) -> CatBoostClassifier:
        defaults = {
            "random_seed": 42,
            "verbose": 0,
        }
        defaults.update(params)
        return CatBoostClassifier(**defaults)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return class predictions as a 1-D array."""
        self._check_trained()
        preds = self.model.predict(X)
        return np.asarray(preds).ravel()

    def _get_param_grid(self) -> dict[str, list]:
        return self.config["models"]["catboost"]["param_grid"]
