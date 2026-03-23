"""Multi-Layer Perceptron classifier."""

from sklearn.neural_network import MLPClassifier

from src.models.base import BaseModel


class MLPModel(BaseModel):
    """MLP neural network with grid search over hidden_layer_sizes and learning_rate_init."""

    name = "mlp"

    def _create_model(self, **params) -> MLPClassifier:
        defaults = {
            "random_state": 42,
            "max_iter": 500,
        }
        defaults.update(params)
        return MLPClassifier(**defaults)

    def _get_param_grid(self) -> dict[str, list]:
        return self.config["models"]["mlp"]["param_grid"]
