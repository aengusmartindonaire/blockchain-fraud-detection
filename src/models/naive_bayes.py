"""Gaussian Naive Bayes classifier."""

from sklearn.naive_bayes import GaussianNB

from src.models.base import BaseModel


class NaiveBayesModel(BaseModel):
    """GaussianNB with grid search over ``var_smoothing``."""

    name = "naive_bayes"

    def _create_model(self, **params) -> GaussianNB:
        return GaussianNB(**params)

    def _get_param_grid(self) -> dict[str, list]:
        return self.config["models"]["naive_bayes"]["param_grid"]
