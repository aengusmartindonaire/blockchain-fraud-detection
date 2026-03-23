"""Stacking ensemble classifier."""

import logging
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import StackingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from src.models.base import BaseModel

logger = logging.getLogger(__name__)


class StackingModel(BaseModel):
    """Stacking ensemble with diverse base learners and a logistic regression meta-learner.

    Base learners: Random Forest, XGBoost, LightGBM, MLP.
    Meta-learner: Logistic Regression.

    Tuning is not grid-searched — the ensemble is trained directly since
    the base learners use their own best-known defaults.
    """

    name = "stacking"

    def _create_model(self, **params) -> StackingClassifier:
        cfg = self.config.get("models", {}).get("stacking", {})
        cv_folds = cfg.get("cv_folds", 5)

        estimators = [
            ("rf", RandomForestClassifier(
                n_estimators=200, max_depth=20, random_state=42,
            )),
            ("xgb", XGBClassifier(
                n_estimators=200, max_depth=6, learning_rate=0.1,
                eval_metric="mlogloss", random_state=42,
            )),
            ("lgbm", LGBMClassifier(
                n_estimators=200, num_leaves=31, learning_rate=0.1,
                verbose=-1, random_state=42,
            )),
            ("mlp", MLPClassifier(
                hidden_layer_sizes=(128, 64), learning_rate_init=0.001,
                max_iter=500, random_state=42,
            )),
        ]

        return StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(
                max_iter=200, multi_class="multinomial", random_state=42,
            ),
            cv=cv_folds,
            stack_method="predict_proba",
            n_jobs=-1,
            **params,
        )

    def _get_param_grid(self) -> dict[str, list]:
        # No grid search for the stacking ensemble
        return {}

    def tune(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> dict:
        """Train the stacking ensemble (no grid search).

        Returns a result dict compatible with the base class interface.
        """
        from sklearn.metrics import accuracy_score

        self.model = self._create_model()
        self.model.fit(X_train, y_train)
        self._is_trained = True

        train_acc = accuracy_score(y_train, self.model.predict(X_train))
        val_acc = accuracy_score(y_val, self.model.predict(X_val))

        self.best_params = {"ensemble": "rf+xgb+lgbm+mlp"}
        result = {
            "best_params": self.best_params,
            "best_score": round(val_acc, 5),
            "results": [
                {
                    "params": self.best_params,
                    "train_accuracy": round(train_acc, 5),
                    "val_accuracy": round(val_acc, 5),
                }
            ],
        }

        logger.info(
            "[%s] Stacking trained — train: %.4f, val: %.4f",
            self.name, train_acc, val_acc,
        )
        return result
