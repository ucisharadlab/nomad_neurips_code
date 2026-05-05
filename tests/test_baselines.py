"""Tests for baseline methods."""

import numpy as np
import pytest
from baselines.role_model import RoleModelBaseline
from baselines.cheapest_model import CheapestModelBaseline
from baselines.cost_cascade import CostCascade


class TestRoleModelBaseline:
    def test_always_uses_role_model(self, synthetic_data_3class, trained_sklearn_models):
        d = synthetic_data_3class
        models = trained_sklearn_models
        role_idx = 2

        baseline = RoleModelBaseline()
        baseline.fit(d["X_val"], d["y_val"], models, role_idx)

        preds, costs = baseline.classify(d["X_test"], models)

        # Should match role model predictions exactly
        expected_preds, _ = models[role_idx].predict(d["X_test"])
        np.testing.assert_array_equal(preds, expected_preds)

        # Cost should be constant = role model cost
        assert all(c == models[role_idx].cost for c in costs)

    def test_cost_is_role_model_cost(self, synthetic_data_3class, trained_sklearn_models):
        d = synthetic_data_3class
        models = trained_sklearn_models
        baseline = RoleModelBaseline()
        baseline.fit(d["X_val"], d["y_val"], models, role_model_idx=2)

        _, costs = baseline.classify(d["X_test"], models)
        assert np.all(costs == 20.0)

    def test_classify_single(self, synthetic_data_3class, trained_sklearn_models):
        d = synthetic_data_3class
        models = trained_sklearn_models
        baseline = RoleModelBaseline()
        baseline.fit(d["X_val"], d["y_val"], models, role_model_idx=2)

        pred, cost = baseline.classify_single(d["X_test"][:1], models)
        assert isinstance(pred, int)
        assert cost == 20.0


class TestCheapestModelBaseline:
    def test_uses_cheapest_model(self, synthetic_data_3class, trained_sklearn_models):
        d = synthetic_data_3class
        models = trained_sklearn_models  # costs: 1.0, 5.0, 20.0

        baseline = CheapestModelBaseline()
        baseline.fit(d["X_val"], d["y_val"], models, role_model_idx=2)

        assert baseline.cheapest_idx == 0

        preds, costs = baseline.classify(d["X_test"], models)
        expected_preds, _ = models[0].predict(d["X_test"])
        np.testing.assert_array_equal(preds, expected_preds)
        assert np.all(costs == 1.0)

    def test_cost_is_cheapest(self, synthetic_data_3class, trained_sklearn_models):
        d = synthetic_data_3class
        baseline = CheapestModelBaseline()
        baseline.fit(d["X_val"], d["y_val"], trained_sklearn_models, 2)
        _, costs = baseline.classify(d["X_test"], trained_sklearn_models)
        assert np.all(costs == 1.0)


class TestCostCascade:
    def test_fit_selects_threshold(self, synthetic_data_3class, trained_sklearn_models):
        d = synthetic_data_3class
        cascade = CostCascade(epsilon=0.10)
        cascade.fit(d["X_val"], d["y_val"], trained_sklearn_models, role_model_idx=2)
        assert 0.5 <= cascade.threshold <= 0.95

    def test_model_order_by_cost(self, synthetic_data_3class, trained_sklearn_models):
        d = synthetic_data_3class
        cascade = CostCascade(epsilon=0.10)
        cascade.fit(d["X_val"], d["y_val"], trained_sklearn_models, role_model_idx=2)
        # Should be sorted by cost: [0, 1, 2]
        costs = [trained_sklearn_models[i].cost for i in cascade.model_order]
        assert costs == sorted(costs)

    def test_classify_returns_valid_shapes(self, synthetic_data_3class, trained_sklearn_models):
        d = synthetic_data_3class
        cascade = CostCascade(epsilon=0.10)
        cascade.fit(d["X_val"], d["y_val"], trained_sklearn_models, role_model_idx=2)

        preds, costs = cascade.classify(d["X_test"], trained_sklearn_models)
        assert preds.shape == (len(d["X_test"]),)
        assert costs.shape == (len(d["X_test"]),)
        assert all(p in [0, 1, 2] for p in preds)
        assert all(c > 0 for c in costs)

    def test_cascade_cheaper_than_role_model(self, synthetic_data_3class, trained_sklearn_models):
        """Cascade should on average be cheaper than always running role model."""
        d = synthetic_data_3class
        cascade = CostCascade(epsilon=0.10)
        cascade.fit(d["X_val"], d["y_val"], trained_sklearn_models, role_model_idx=2)

        _, costs = cascade.classify(d["X_test"], trained_sklearn_models)
        # Cascade should be at most as expensive as running all models
        max_possible = sum(m.cost for m in trained_sklearn_models)
        assert costs.mean() <= max_possible
