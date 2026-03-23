"""XGBoost gradient boosting classifier."""

from xgboost import XGBClassifier

from src.models.base import BaseModel


class XGBoostModel(BaseModel):
    """XGBoost with grid search over learning_rate, max_depth, and n_estimators."""

    name = "xgboost"

    def _create_model(self, **params) -> XGBClassifier:
        defaults = {
            "random_state": 42,
            "eval_metric": "mlogloss",
            "use_label_encoder": False,
        }
        defaults.update(params)
        return XGBClassifier(**defaults)

    def _get_param_grid(self) -> dict[str, list]:
        return self.config["models"]["xgboost"]["param_grid"]
