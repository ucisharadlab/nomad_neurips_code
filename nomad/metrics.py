"""Evaluation metrics for cascade methods."""

import numpy as np
from sklearn.metrics import f1_score


def per_class_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Compute per-class F1 scores."""
    return f1_score(y_true, y_pred, labels=range(n_classes), average=None, zero_division=0)


def evaluate_cascade(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    costs: np.ndarray,
    role_model_quality: np.ndarray,
    role_model_cost: float,
    epsilon: float,
    n_classes: int,
) -> dict:
    """Evaluate a cascade method's predictions.

    Returns dict with: macro_f1, per_class_f1, avg_cost, speedup,
    n_violations, violated_classes.
    """
    pcf1 = per_class_f1(y_true, y_pred, n_classes)
    macro = pcf1.mean()
    avg_cost = costs.mean()
    speedup = role_model_cost / avg_cost if avg_cost > 0 else float("inf")

    # Check epsilon-comparability per class
    threshold = (1 - epsilon) * role_model_quality
    violated = []
    for j in range(n_classes):
        if role_model_quality[j] > 0 and pcf1[j] < threshold[j]:
            violated.append(j)

    return {
        "macro_f1": float(macro),
        "per_class_f1": pcf1.tolist(),
        "avg_cost": float(avg_cost),
        "speedup": float(speedup),
        "n_violations": len(violated),
        "violated_classes": violated,
    }


def compute_speedup(role_model_cost: float, method_cost: float) -> float:
    if method_cost <= 0:
        return float("inf")
    return role_model_cost / method_cost


def check_epsilon_comparable(
    method_quality: np.ndarray, role_model_quality: np.ndarray, epsilon: float
) -> tuple[bool, list[int]]:
    """Check if method is epsilon-comparable to role model.

    Returns (is_comparable, list_of_violated_class_indices).
    """
    threshold = (1 - epsilon) * role_model_quality
    violated = []
    for j in range(len(method_quality)):
        if role_model_quality[j] > 0 and method_quality[j] < threshold[j]:
            violated.append(j)
    return len(violated) == 0, violated
