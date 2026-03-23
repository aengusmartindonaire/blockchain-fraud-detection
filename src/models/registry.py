"""Model registry — look up model classes by name."""

from src.models.base import BaseModel
from src.models.catboost_model import CatBoostModel
from src.models.lightgbm_model import LightGBMModel
from src.models.logistic import LogisticModel
from src.models.mlp import MLPModel
from src.models.random_forest import RandomForestModel
from src.models.stacking import StackingModel
from src.models.xgboost_model import XGBoostModel

_REGISTRY: dict[str, type[BaseModel]] = {
    "random_forest": RandomForestModel,
    "xgboost": XGBoostModel,
    "lightgbm": LightGBMModel,
    "catboost": CatBoostModel,
    "mlp": MLPModel,
    "logistic_regression": LogisticModel,
    "stacking": StackingModel,
}


def get(name: str, config: dict) -> BaseModel:
    """Instantiate a model by name.

    Args:
        name: One of the registered model names.
        config: Full application config dict.

    Returns:
        An instance of the requested model.

    Raises:
        KeyError: If the name is not registered.
    """
    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY))
        raise KeyError(f"Unknown model '{name}'. Available: {available}")
    return _REGISTRY[name](config)


def list_models() -> list[str]:
    """Return sorted list of available model names."""
    return sorted(_REGISTRY.keys())
