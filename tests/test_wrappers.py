"""Tests for models.wrapper module."""

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from models.wrapper import SklearnModelWrapper, LLMModelWrapper


class TestSklearnModelWrapper:
    def test_predict_shapes(self):
        dt = DecisionTreeClassifier(random_state=42)
        X_train = np.random.randn(50, 5)
        y_train = np.random.randint(0, 3, 50)
        dt.fit(X_train, y_train)

        wrapper = SklearnModelWrapper(dt, cost_ms=2.5)
        X_test = np.random.randn(10, 5)
        preds, probs = wrapper.predict(X_test)

        assert preds.shape == (10,)
        assert probs.shape == (10, 3)

    def test_cost_attribute(self):
        dt = DecisionTreeClassifier()
        dt.fit(np.random.randn(10, 3), np.array([0, 1, 2] * 3 + [0]))
        wrapper = SklearnModelWrapper(dt, cost_ms=3.14)
        assert wrapper.cost == 3.14

    def test_probabilities_sum_to_one(self):
        lr = LogisticRegression(random_state=42, max_iter=200)
        X = np.random.randn(30, 4)
        y = np.random.randint(0, 2, 30)
        lr.fit(X, y)
        wrapper = SklearnModelWrapper(lr, cost_ms=1.0)

        _, probs = wrapper.predict(X[:5])
        row_sums = probs.sum(axis=1)
        np.testing.assert_array_almost_equal(row_sums, np.ones(5))

    def test_predictions_match_underlying_model(self):
        dt = DecisionTreeClassifier(random_state=42)
        X = np.random.randn(30, 4)
        y = np.random.randint(0, 3, 30)
        dt.fit(X, y)
        wrapper = SklearnModelWrapper(dt, cost_ms=1.0)

        preds_wrapper, _ = wrapper.predict(X[:10])
        preds_direct = dt.predict(X[:10])
        np.testing.assert_array_equal(preds_wrapper, preds_direct)


class TestLLMModelWrapper:
    def test_predict_by_index(self):
        n = 100
        n_classes = 5
        predictions = np.random.randint(0, n_classes, n)
        probabilities = np.random.dirichlet(np.ones(n_classes), size=n)

        wrapper = LLMModelWrapper("test-model", predictions, probabilities, cost_ms=50.0)

        # Query indices 3, 7, 15
        indices = np.array([[3], [7], [15]])
        preds, probs = wrapper.predict(indices)

        assert preds.shape == (3,)
        assert probs.shape == (3, n_classes)
        np.testing.assert_array_equal(preds, predictions[[3, 7, 15]])
        np.testing.assert_array_almost_equal(probs, probabilities[[3, 7, 15]])

    def test_cost_attribute(self):
        wrapper = LLMModelWrapper("m", np.array([0]), np.array([[1.0]]), cost_ms=100.0)
        assert wrapper.cost == 100.0

    def test_single_index(self):
        predictions = np.array([2, 0, 1])
        probabilities = np.array([[0.1, 0.1, 0.8], [0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
        wrapper = LLMModelWrapper("m", predictions, probabilities, cost_ms=10.0)

        preds, probs = wrapper.predict(np.array([[1]]))
        assert preds[0] == 0
        np.testing.assert_array_almost_equal(probs[0], [0.7, 0.2, 0.1])
