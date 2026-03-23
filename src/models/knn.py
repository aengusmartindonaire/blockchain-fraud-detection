"""K-Nearest Neighbors classifier."""

from sklearn.neighbors import KNeighborsClassifier

from src.models.base import BaseModel


class KNNModel(BaseModel):
    """KNN with grid search over ``n_neighbors``."""

    name = "knn"

    def _create_model(self, **params) -> KNeighborsClassifier:
        return KNeighborsClassifier(**params)

    def _get_param_grid(self) -> dict[str, list]:
        return self.config["models"]["knn"]["param_grid"]
