"""Abstract base class for all baseline methods."""

from abc import ABC, abstractmethod
import numpy as np


class Baseline(ABC):
    """Common interface for cascade/routing baselines."""

    name: str = "baseline"

    @abstractmethod
    def fit(self, X_val: np.ndarray, y_val: np.ndarray, models: list, role_model_idx: int) -> None:
        """Offline training/calibration on validation data.

        Args:
            X_val: Validation inputs.
            y_val: Validation labels.
            models: List of ModelWrapper objects (with .predict() and .cost).
            role_model_idx: Index of the role (most expensive/best) model.
        """
        ...

    @abstractmethod
    def classify_single(self, x: np.ndarray, models: list) -> tuple[int, float]:
        """Classify a single input.

        Returns:
            (prediction, cost) where cost is total inference cost incurred.
        """
        ...

    def classify(self, X: np.ndarray, models: list) -> tuple[np.ndarray, np.ndarray]:
        """Classify a batch of inputs.

        Returns:
            (predictions, costs) arrays.
        """
        preds = np.empty(len(X), dtype=int)
        costs = np.empty(len(X), dtype=float)
        for i in range(len(X)):
            preds[i], costs[i] = self.classify_single(X[i:i+1], models)
        return preds, costs
