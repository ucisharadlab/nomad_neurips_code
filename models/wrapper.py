"""Model wrapper implementations for the ModelWrapper protocol."""

import numpy as np


class SklearnModelWrapper:
    """Wraps sklearn classifiers to ModelWrapper interface."""

    def __init__(self, model, cost_ms: float):
        self.model = model
        self.cost = cost_ms

    def predict(self, X) -> tuple[np.ndarray, np.ndarray]:
        preds = self.model.predict(X)
        probs = self.model.predict_proba(X)
        return preds, probs


class LLMModelWrapper:
    """Wraps pre-computed LLM predictions to ModelWrapper interface."""

    def __init__(
        self,
        name: str,
        predictions: np.ndarray,
        probabilities: np.ndarray,
        cost_ms: float,
    ):
        """Pre-computed predictions/probs (LLM inference is expensive, done once).

        Args:
            name: Model identifier (e.g. "qwen2.5-7b").
            predictions: Array of shape (N,) with class predictions.
            probabilities: Array of shape (N, n_classes) with class probabilities.
            cost_ms: Average inference latency in milliseconds.
        """
        self.name = name
        self._predictions = predictions
        self._probabilities = probabilities
        self.cost = cost_ms

    def predict(self, X) -> tuple[np.ndarray, np.ndarray]:
        """X contains integer indices into the stored prediction arrays."""
        indices = X.flatten().astype(int)
        return self._predictions[indices], self._probabilities[indices]
