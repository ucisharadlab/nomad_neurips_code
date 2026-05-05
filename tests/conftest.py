"""Shared test fixtures for NOMAD tests."""

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from models.wrapper import SklearnModelWrapper


class SimpleModel:
    """Minimal model implementing the ModelWrapper protocol for testing."""

    def __init__(self, n_classes: int, cost: float, accuracy: float = 0.8, seed: int = 42):
        self.cost = cost
        self.n_classes = n_classes
        self.accuracy = accuracy
        self.rng = np.random.RandomState(seed)

    def predict(self, X):
        n = len(X)
        preds = np.zeros(n, dtype=int)
        probs = np.zeros((n, self.n_classes))
        for i in range(n):
            # Use a deterministic hash of the input to get consistent predictions
            h = hash(X[i].tobytes()) % self.n_classes
            preds[i] = h
            probs[i] = np.ones(self.n_classes) * (1 - self.accuracy) / (self.n_classes - 1)
            probs[i][h] = self.accuracy
        return preds, probs


class PerfectModel:
    """Model that always predicts ground truth (requires y to be set)."""

    def __init__(self, cost: float, y: np.ndarray, n_classes: int):
        self.cost = cost
        self._y = y
        self.n_classes = n_classes
        self._call_count = 0

    def predict(self, X):
        n = len(X)
        preds = np.zeros(n, dtype=int)
        probs = np.zeros((n, self.n_classes))
        for i in range(n):
            idx = self._call_count + i
            if idx < len(self._y):
                c = self._y[idx]
            else:
                c = 0
            preds[i] = c
            probs[i] = 0.01
            probs[i][c] = 0.95
        return preds, probs


class FixedModel:
    """Model that returns fixed predictions regardless of input."""

    def __init__(self, predictions: np.ndarray, probabilities: np.ndarray, cost: float):
        self.cost = cost
        self._predictions = predictions
        self._probabilities = probabilities
        self._idx = 0

    def predict(self, X):
        n = len(X)
        start = self._idx
        end = start + n
        preds = self._predictions[start:end]
        probs = self._probabilities[start:end]
        self._idx = end
        return preds, probs

    def reset(self):
        self._idx = 0


@pytest.fixture
def synthetic_data_3class():
    """Generate synthetic 3-class classification data."""
    rng = np.random.RandomState(42)
    n_samples = 200
    n_features = 10
    n_classes = 3

    X = rng.randn(n_samples, n_features)
    y = rng.randint(0, n_classes, n_samples)

    # Split into train/val/test
    X_train, y_train = X[:100], y[:100]
    X_val, y_val = X[100:150], y[100:150]
    X_test, y_test = X[150:], y[150:]

    return {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
        "n_classes": n_classes, "n_features": n_features,
    }


@pytest.fixture
def trained_sklearn_models(synthetic_data_3class):
    """Train 3 sklearn models of increasing complexity/cost."""
    d = synthetic_data_3class
    X_train, y_train = d["X_train"], d["y_train"]

    # Simple: Decision Tree (cheap)
    dt = DecisionTreeClassifier(random_state=42, max_depth=3)
    dt.fit(X_train, y_train)
    m0 = SklearnModelWrapper(dt, cost_ms=1.0)

    # Medium: Logistic Regression
    lr = LogisticRegression(random_state=42, max_iter=200)
    lr.fit(X_train, y_train)
    m1 = SklearnModelWrapper(lr, cost_ms=5.0)

    # Expensive: Random Forest (role model)
    rf = RandomForestClassifier(random_state=42, n_estimators=50)
    rf.fit(X_train, y_train)
    m2 = SklearnModelWrapper(rf, cost_ms=20.0)

    return [m0, m1, m2]  # role_model_idx = 2


@pytest.fixture
def simple_models_3class():
    """Three SimpleModel instances with different costs."""
    return [
        SimpleModel(n_classes=3, cost=1.0, accuracy=0.5, seed=10),
        SimpleModel(n_classes=3, cost=5.0, accuracy=0.7, seed=20),
        SimpleModel(n_classes=3, cost=20.0, accuracy=0.95, seed=30),
    ]
