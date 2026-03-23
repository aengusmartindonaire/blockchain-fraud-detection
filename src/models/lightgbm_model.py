"""LightGBM gradient boosting classifier."""

from lightgbm import LGBMClassifier

from src.models.base import BaseModel


class LightGBMModel(BaseModel):
    """LightGBM with grid search over learning_rate, num_leaves, and n_estimators."""

    name = "lightgbm"

    def _create_model(self, **params) -> LGBMClassifier:
        defaults = {
            "random_state": 42,
            "verbose": -1,
        }
        defaults.update(params)
        return LGBMClassifier(**defaults)

    def _get_param_grid(self) -> dict[str, list]:
        return self.config["models"]["lightgbm"]["param_grid"]
