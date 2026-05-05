"""Confusion matrix analysis and exit class computation."""

import numpy as np
from typing import Protocol, runtime_checkable


@runtime_checkable
class ModelWrapper(Protocol):
    """Interface that all models must implement."""
    cost: float  # Average inference time in ms

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (class_predictions, probability_matrix)."""
        ...


class ConfusionAnalyzer:
    """Computes confusion matrices, exit classes, and passthrough probabilities."""

    def __init__(self, n_classes: int, epsilon: float = 0.10):
        self.n_classes = n_classes
        self.epsilon = epsilon

    def compute_confusion_matrix(
        self, model: ModelWrapper, X_val: np.ndarray, y_val: np.ndarray
    ) -> np.ndarray:
        """Compute normalized confusion matrix. CM[j,k] = P(predict k | true j)."""
        preds, _ = model.predict(X_val)
        cm = np.zeros((self.n_classes, self.n_classes))
        for j in range(self.n_classes):
            mask = y_val == j
            if mask.sum() == 0:
                continue
            for k in range(self.n_classes):
                cm[j, k] = (preds[mask] == k).sum() / mask.sum()
        return cm

    @staticmethod
    def per_class_f1(cm: np.ndarray) -> np.ndarray:
        """Compute per-class F1 from a normalized confusion matrix."""
        n = cm.shape[0]
        # Unnormalize: need counts. Use row sums as class sizes.
        # For F1, we need precision and recall per class.
        # recall(j) = cm[j,j] (true positive rate for class j)
        # precision(j) = cm[j,j] * n_j / sum_k(cm[k,j] * n_k)
        # But we don't have n_j here. Use uniform assumption or just recall * precision from cm.
        # Actually with normalized cm, recall = cm[j,j] = TP / (TP + FN) for class j.
        # For precision we need: P(true=j | pred=j) which requires class priors.
        # Standard approach: assume uniform priors for per-class F1 from confusion matrix.
        f1 = np.zeros(n)
        recall = np.diag(cm)  # cm[j,j] = P(pred=j | true=j)
        # precision(j) = cm[j,j] / sum_k cm[k,j] (with uniform priors)
        col_sums = cm.sum(axis=0)
        precision = np.where(col_sums > 0, np.diag(cm) / col_sums, 0.0)
        denom = precision + recall
        f1 = np.where(denom > 0, 2 * precision * recall / denom, 0.0)
        return f1

    @staticmethod
    def per_class_f1_weighted(cm: np.ndarray, class_counts: np.ndarray) -> np.ndarray:
        """Compute per-class F1 using actual class counts for precision."""
        n = cm.shape[0]
        recall = np.diag(cm)
        # Weighted column sums: sum_k cm[k,j] * n_k
        weighted_col = (cm * class_counts[:, None]).sum(axis=0)
        # precision(j) = cm[j,j] * n_j / weighted_col[j]
        precision = np.where(
            weighted_col > 0,
            np.diag(cm) * class_counts / weighted_col,
            0.0,
        )
        denom = precision + recall
        f1 = np.where(denom > 0, 2 * precision * recall / denom, 0.0)
        return f1

    def compute_exit_classes(
        self,
        model_f1: np.ndarray,
        role_model_f1: np.ndarray,
    ) -> set[int]:
        """Identify exit classes: where model quality >= (1-epsilon) * role model quality.

        Exit classes are computed independently for each model from that model's
        own per-class F1. There is NO monotonicity assumption across the model
        portfolio: a more expensive model need not have every cheaper model's
        exit classes as a subset. Models trained on different data (or with
        different architectures) can have uncorrelated error patterns, so their
        exit-class sets generally do not nest. The downstream chain-safety
        check (nomad.safety) and greedy selection (nomad.selection) make no
        monotonicity assumption either — they operate on the per-model
        exit-class sets as they are.
        """
        threshold = (1 - self.epsilon) * role_model_f1
        # Handle classes where role model has 0 F1 (any model is acceptable)
        exits = set()
        for j in range(self.n_classes):
            if role_model_f1[j] == 0 or model_f1[j] >= threshold[j]:
                exits.add(j)
        return exits

    @staticmethod
    def compute_passthrough_probs(
        cm: np.ndarray, exit_classes: set[int]
    ) -> dict[int, float]:
        """For non-exit classes, compute P(input passes through without premature capture).

        passthrough(M_i, C_j) = 1 - sum(cm[j,k] for k in exit_classes)
        """
        n = cm.shape[0]
        probs = {}
        ec_list = sorted(exit_classes)
        for j in range(n):
            if j in exit_classes:
                continue
            capture_prob = sum(cm[j, k] for k in ec_list)
            probs[j] = 1.0 - capture_prob
        return probs
