"""Random Forest classifier."""

from sklearn.ensemble import RandomForestClassifier

from src.models.base import BaseModel


class RandomForestModel(BaseModel):
    """Random Forest with grid search over ``n_estimators`` and ``max_depth``."""

    name = "random_forest"

    def _create_model(self, **params) -> RandomForestClassifier:
        defaults = {"random_state": 42}
        defaults.update(params)
        return RandomForestClassifier(**defaults)

    def _get_param_grid(self) -> dict[str, list]:
        return self.config["models"]["random_forest"]["param_grid"]
