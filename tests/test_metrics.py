"""Tests for nomad.metrics module."""

import numpy as np
import pytest
from nomad.metrics import evaluate_cascade, per_class_f1, compute_speedup, check_epsilon_comparable


class TestPerClassF1:
    def test_perfect_predictions(self):
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 0, 1, 1, 2, 2])
        f1 = per_class_f1(y_true, y_pred, n_classes=3)
        np.testing.assert_array_almost_equal(f1, [1.0, 1.0, 1.0])

    def test_all_wrong(self):
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([1, 1, 2, 2, 0, 0])
        f1 = per_class_f1(y_true, y_pred, n_classes=3)
        np.testing.assert_array_almost_equal(f1, [0.0, 0.0, 0.0])

    def test_shape(self):
        y_true = np.array([0, 1, 2, 0, 1])
        y_pred = np.array([0, 1, 2, 1, 0])
        f1 = per_class_f1(y_true, y_pred, n_classes=3)
        assert f1.shape == (3,)


class TestEvaluateCascade:
    def test_perfect_cascade(self):
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 0, 1, 1, 2, 2])
        costs = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        role_quality = np.array([1.0, 1.0, 1.0])
        result = evaluate_cascade(y_true, y_pred, costs, role_quality,
                                  role_model_cost=10.0, epsilon=0.10, n_classes=3)
        assert result["macro_f1"] == pytest.approx(1.0)
        assert result["n_violations"] == 0
        assert result["speedup"] == pytest.approx(10.0)
        assert result["avg_cost"] == pytest.approx(1.0)

    def test_violation_detected(self):
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        y_pred = np.array([0, 0, 0, 0, 0, 0, 0, 1])  # Very bad on class 1
        costs = np.array([1.0] * 8)
        role_quality = np.array([1.0, 1.0])
        result = evaluate_cascade(y_true, y_pred, costs, role_quality,
                                  role_model_cost=10.0, epsilon=0.10, n_classes=2)
        assert result["n_violations"] > 0
        assert 1 in result["violated_classes"]

    def test_speedup_calculation(self):
        y_true = np.array([0, 1])
        y_pred = np.array([0, 1])
        costs = np.array([5.0, 5.0])
        role_quality = np.array([1.0, 1.0])
        result = evaluate_cascade(y_true, y_pred, costs, role_quality,
                                  role_model_cost=20.0, epsilon=0.10, n_classes=2)
        assert result["speedup"] == pytest.approx(4.0)

    def test_zero_cost_infinite_speedup(self):
        y_true = np.array([0, 1])
        y_pred = np.array([0, 1])
        costs = np.array([0.0, 0.0])
        role_quality = np.array([1.0, 1.0])
        result = evaluate_cascade(y_true, y_pred, costs, role_quality,
                                  role_model_cost=10.0, epsilon=0.10, n_classes=2)
        assert result["speedup"] == float("inf")

    def test_result_keys(self):
        y_true = np.array([0, 1])
        y_pred = np.array([0, 1])
        costs = np.array([1.0, 1.0])
        role_quality = np.array([1.0, 1.0])
        result = evaluate_cascade(y_true, y_pred, costs, role_quality,
                                  role_model_cost=10.0, epsilon=0.10, n_classes=2)
        expected_keys = {"macro_f1", "per_class_f1", "avg_cost", "speedup",
                         "n_violations", "violated_classes"}
        assert set(result.keys()) == expected_keys


class TestComputeSpeedup:
    def test_basic(self):
        assert compute_speedup(10.0, 2.0) == pytest.approx(5.0)

    def test_zero_method_cost(self):
        assert compute_speedup(10.0, 0.0) == float("inf")

    def test_same_cost(self):
        assert compute_speedup(5.0, 5.0) == pytest.approx(1.0)


class TestCheckEpsilonComparable:
    def test_comparable(self):
        method = np.array([0.85, 0.80, 0.90])
        role = np.array([0.90, 0.85, 0.90])
        is_comp, violated = check_epsilon_comparable(method, role, epsilon=0.10)
        assert is_comp is True
        assert violated == []

    def test_not_comparable(self):
        method = np.array([0.50, 0.80])
        role = np.array([0.90, 0.85])
        is_comp, violated = check_epsilon_comparable(method, role, epsilon=0.10)
        assert is_comp is False
        assert 0 in violated

    def test_zero_role_quality_ignored(self):
        """Classes where role model has 0 quality should never violate."""
        method = np.array([0.0, 0.80])
        role = np.array([0.0, 0.85])
        is_comp, violated = check_epsilon_comparable(method, role, epsilon=0.10)
        assert is_comp is True
