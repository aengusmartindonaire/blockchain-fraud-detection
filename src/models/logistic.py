"""Logistic Regression classifier."""

from sklearn.linear_model import LogisticRegression

from src.models.base import BaseModel


class LogisticModel(BaseModel):
    """Multinomial Logistic Regression with grid search over ``C`` and ``max_iter``."""

    name = "logistic_regression"

    def _create_model(self, **params) -> LogisticRegression:
        defaults = {"solver": "lbfgs", "max_iter": 200}
        defaults.update(params)
        return LogisticRegression(**defaults)

    def _get_param_grid(self) -> dict[str, list]:
        grid = self.config["models"]["logistic_regression"]["param_grid"].copy()
        # multi_class and max_iter are fixed defaults, not tuned via grid
        grid.pop("multi_class", None)
        grid.pop("max_iter", None)
        return grid
