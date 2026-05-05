"""Tests for nomad.confusion module."""

import numpy as np
import pytest
from nomad.confusion import ConfusionAnalyzer


class TestConfusionMatrix:
    def test_perfect_model_diagonal(self):
        """Perfect model should produce identity confusion matrix."""
        n_classes = 3
        analyzer = ConfusionAnalyzer(n_classes, epsilon=0.10)

        class PerfectModel:
            cost = 1.0
            def predict(self, X):
                # Return the "true" labels encoded in X[:, 0]
                preds = X[:, 0].astype(int)
                probs = np.eye(n_classes)[preds]
                return preds, probs

        model = PerfectModel()
        X_val = np.array([[0, 0], [0, 0], [1, 0], [1, 0], [2, 0], [2, 0]])
        y_val = np.array([0, 0, 1, 1, 2, 2])

        cm = analyzer.compute_confusion_matrix(model, X_val, y_val)
        np.testing.assert_array_almost_equal(cm, np.eye(n_classes))

    def test_confusion_matrix_shape(self, synthetic_data_3class, trained_sklearn_models):
        d = synthetic_data_3class
        analyzer = ConfusionAnalyzer(d["n_classes"], epsilon=0.10)
        cm = analyzer.compute_confusion_matrix(trained_sklearn_models[0], d["X_val"], d["y_val"])
        assert cm.shape == (3, 3)

    def test_confusion_matrix_rows_sum_to_one(self, synthetic_data_3class, trained_sklearn_models):
        d = synthetic_data_3class
        analyzer = ConfusionAnalyzer(d["n_classes"], epsilon=0.10)
        cm = analyzer.compute_confusion_matrix(trained_sklearn_models[0], d["X_val"], d["y_val"])
        row_sums = cm.sum(axis=1)
        # Rows with data should sum to 1
        for j in range(3):
            if (d["y_val"] == j).sum() > 0:
                assert abs(row_sums[j] - 1.0) < 1e-10

    def test_empty_class_row_is_zero(self):
        """If a class has no samples in y_val, its CM row should be all zeros."""
        analyzer = ConfusionAnalyzer(n_classes=3, epsilon=0.10)

        class DummyModel:
            cost = 1.0
            def predict(self, X):
                return np.zeros(len(X), dtype=int), np.ones((len(X), 3)) / 3

        X = np.random.randn(10, 2)
        y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])  # no class 2
        cm = analyzer.compute_confusion_matrix(DummyModel(), X, y)
        np.testing.assert_array_equal(cm[2], [0, 0, 0])


class TestPerClassF1:
    def test_perfect_cm_gives_f1_one(self):
        cm = np.eye(3)
        f1 = ConfusionAnalyzer.per_class_f1(cm)
        np.testing.assert_array_almost_equal(f1, [1.0, 1.0, 1.0])

    def test_zero_cm_gives_f1_zero(self):
        cm = np.zeros((3, 3))
        f1 = ConfusionAnalyzer.per_class_f1(cm)
        np.testing.assert_array_equal(f1, [0, 0, 0])

    def test_f1_between_zero_and_one(self, synthetic_data_3class, trained_sklearn_models):
        d = synthetic_data_3class
        analyzer = ConfusionAnalyzer(d["n_classes"], epsilon=0.10)
        cm = analyzer.compute_confusion_matrix(trained_sklearn_models[0], d["X_val"], d["y_val"])
        f1 = ConfusionAnalyzer.per_class_f1(cm)
        assert all(0 <= v <= 1 for v in f1)

    def test_weighted_f1_with_uniform_counts(self):
        cm = np.eye(3)
        counts = np.array([10, 10, 10])
        f1 = ConfusionAnalyzer.per_class_f1_weighted(cm, counts)
        np.testing.assert_array_almost_equal(f1, [1.0, 1.0, 1.0])

    def test_weighted_f1_shape(self):
        cm = np.random.dirichlet([1, 1, 1], size=3)
        counts = np.array([50, 30, 20])
        f1 = ConfusionAnalyzer.per_class_f1_weighted(cm, counts)
        assert f1.shape == (3,)
        assert all(0 <= v <= 1 for v in f1)


class TestExitClasses:
    def test_perfect_model_all_exit(self):
        """A model matching the role model should have all classes as exit classes."""
        analyzer = ConfusionAnalyzer(n_classes=3, epsilon=0.10)
        model_f1 = np.array([0.9, 0.8, 0.95])
        role_f1 = np.array([0.9, 0.8, 0.95])
        exits = analyzer.compute_exit_classes(model_f1, role_f1)
        assert exits == {0, 1, 2}

    def test_weak_model_no_exit(self):
        """A model much worse than role model should have no exit classes."""
        analyzer = ConfusionAnalyzer(n_classes=3, epsilon=0.05)
        model_f1 = np.array([0.1, 0.1, 0.1])
        role_f1 = np.array([0.9, 0.9, 0.9])
        exits = analyzer.compute_exit_classes(model_f1, role_f1)
        assert len(exits) == 0

    def test_partial_exit(self):
        """Model good on some classes, bad on others."""
        analyzer = ConfusionAnalyzer(n_classes=3, epsilon=0.10)
        model_f1 = np.array([0.95, 0.1, 0.85])
        role_f1 = np.array([0.9, 0.9, 0.9])
        # threshold = 0.9 * role_f1 = [0.81, 0.81, 0.81]
        exits = analyzer.compute_exit_classes(model_f1, role_f1)
        assert 0 in exits  # 0.95 >= 0.81
        assert 1 not in exits  # 0.1 < 0.81
        assert 2 in exits  # 0.85 >= 0.81

    def test_zero_role_model_quality_always_exit(self):
        """If role model has 0 F1 on a class, any model is acceptable."""
        analyzer = ConfusionAnalyzer(n_classes=3, epsilon=0.10)
        model_f1 = np.array([0.0, 0.5, 0.0])
        role_f1 = np.array([0.0, 0.9, 0.0])
        exits = analyzer.compute_exit_classes(model_f1, role_f1)
        assert 0 in exits  # role has 0, so exit
        assert 2 in exits  # role has 0, so exit

    def test_higher_epsilon_more_exits(self):
        analyzer_tight = ConfusionAnalyzer(n_classes=3, epsilon=0.01)
        analyzer_loose = ConfusionAnalyzer(n_classes=3, epsilon=0.20)
        model_f1 = np.array([0.85, 0.80, 0.75])
        role_f1 = np.array([0.90, 0.90, 0.90])
        exits_tight = analyzer_tight.compute_exit_classes(model_f1, role_f1)
        exits_loose = analyzer_loose.compute_exit_classes(model_f1, role_f1)
        assert len(exits_tight) <= len(exits_loose)


class TestPassthroughProbs:
    def test_exit_classes_excluded(self):
        cm = np.eye(3)
        exit_classes = {0, 2}
        probs = ConfusionAnalyzer.compute_passthrough_probs(cm, exit_classes)
        assert 0 not in probs
        assert 2 not in probs
        assert 1 in probs

    def test_perfect_cm_passthrough(self):
        """With identity CM and class 0 as exit, class 1 should pass through
        (never predicted as class 0)."""
        cm = np.eye(3)
        exit_classes = {0}
        probs = ConfusionAnalyzer.compute_passthrough_probs(cm, exit_classes)
        # For class 1: capture_prob = cm[1, 0] = 0 -> passthrough = 1.0
        assert abs(probs[1] - 1.0) < 1e-10
        assert abs(probs[2] - 1.0) < 1e-10

    def test_high_confusion_low_passthrough(self):
        """If model predicts exit class often for non-exit class, passthrough is low."""
        cm = np.array([
            [0.9, 0.05, 0.05],
            [0.7, 0.2, 0.1],   # class 1 often predicted as class 0
            [0.1, 0.1, 0.8],
        ])
        exit_classes = {0}
        probs = ConfusionAnalyzer.compute_passthrough_probs(cm, exit_classes)
        assert probs[1] == pytest.approx(0.3)  # 1 - 0.7
        assert probs[2] == pytest.approx(0.9)  # 1 - 0.1
