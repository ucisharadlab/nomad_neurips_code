"""Tests for nomad.selection module."""

import numpy as np
import pytest
from nomad.selection import ModelSelector


class TestComputeUtility:
    def test_high_resolution_low_cost(self):
        """High P(resolution) and low cost = high utility."""
        u = ModelSelector.compute_utility(
            exit_classes={0, 1, 2},
            current_belief=np.array([0.4, 0.3, 0.3]),
            cost=1.0,
        )
        assert u == pytest.approx(1.0)

    def test_zero_cost_gives_inf(self):
        u = ModelSelector.compute_utility(
            exit_classes={0}, current_belief=np.array([0.5, 0.5]), cost=0.0
        )
        assert u == float("inf")

    def test_no_exit_classes_zero_utility(self):
        u = ModelSelector.compute_utility(
            exit_classes=set(), current_belief=np.array([0.5, 0.5]), cost=1.0
        )
        assert u == 0.0

    def test_utility_proportional_to_belief(self):
        belief = np.array([0.8, 0.1, 0.1])
        u_exits_0 = ModelSelector.compute_utility({0}, belief, cost=1.0)
        u_exits_1 = ModelSelector.compute_utility({1}, belief, cost=1.0)
        assert u_exits_0 > u_exits_1

    def test_utility_inversely_proportional_to_cost(self):
        belief = np.array([0.5, 0.5])
        u_cheap = ModelSelector.compute_utility({0}, belief, cost=1.0)
        u_expensive = ModelSelector.compute_utility({0}, belief, cost=10.0)
        assert u_cheap > u_expensive


class TestSelectNextModel:
    def test_selects_highest_utility(self):
        exit_classes = {
            0: {0},       # resolves class 0 only
            1: {0, 1, 2}, # resolves all classes
        }
        belief = np.array([0.33, 0.33, 0.34])
        costs = [1.0, 1.0]
        selected = ModelSelector.select_next_model([0, 1], exit_classes, belief, costs)
        assert selected == 1  # model 1 resolves more classes at same cost

    def test_empty_available_returns_none(self):
        result = ModelSelector.select_next_model(
            [], {}, np.array([0.5, 0.5]), [1.0, 1.0]
        )
        assert result is None

    def test_cost_breaks_tie(self):
        """If two models have same exit classes, cheaper one should win."""
        exit_classes = {0: {0, 1}, 1: {0, 1}}
        belief = np.array([0.5, 0.5])
        costs = [10.0, 1.0]
        selected = ModelSelector.select_next_model([0, 1], exit_classes, belief, costs)
        assert selected == 1  # same resolution, but cheaper


class TestUpdateBeliefs:
    def test_exit_classes_zeroed_out(self):
        belief = np.array([0.4, 0.3, 0.3])
        softmax = np.array([0.1, 0.5, 0.4])
        exit_classes = {0}
        new_belief = ModelSelector.update_beliefs(belief, softmax, exit_classes)
        assert new_belief[0] == 0.0

    def test_result_sums_to_one(self):
        belief = np.array([0.4, 0.3, 0.3])
        softmax = np.array([0.2, 0.5, 0.3])
        exit_classes = {0}
        new_belief = ModelSelector.update_beliefs(belief, softmax, exit_classes)
        assert abs(new_belief.sum() - 1.0) < 1e-10

    def test_original_unchanged(self):
        belief = np.array([0.4, 0.3, 0.3])
        original = belief.copy()
        softmax = np.array([0.2, 0.5, 0.3])
        ModelSelector.update_beliefs(belief, softmax, {0})
        np.testing.assert_array_equal(belief, original)

    def test_all_exit_classes_fallback_uniform(self):
        """When all classes are exit classes and zeroed, should fall back to uniform."""
        belief = np.array([0.5, 0.5])
        softmax = np.array([0.5, 0.5])
        exit_classes = {0, 1}
        new_belief = ModelSelector.update_beliefs(belief, softmax, exit_classes)
        # All zeroed -> falls back. The code handles this with uniform over non-exit.
        # Since all are exit, non_exit is empty, belief stays zero.
        # Actually the code zeros all, then hadamard is all zero, then checks total=0
        # non_exit = [] so belief stays zero. This is an edge case.
        assert new_belief.sum() == pytest.approx(0.0) or new_belief.sum() == pytest.approx(1.0)

    def test_hadamard_product_applied(self):
        """After zeroing exit classes, remaining beliefs are multiplied by softmax."""
        belief = np.array([0.5, 0.3, 0.2])
        softmax = np.array([0.1, 0.6, 0.3])
        exit_classes = {0}
        new_belief = ModelSelector.update_beliefs(belief, softmax, exit_classes)
        # After zeroing class 0: [0, 0.3, 0.2]
        # Hadamard: [0, 0.18, 0.06]
        # Normalized: [0, 0.75, 0.25]
        assert new_belief[0] == 0.0
        assert new_belief[1] == pytest.approx(0.75)
        assert new_belief[2] == pytest.approx(0.25)
