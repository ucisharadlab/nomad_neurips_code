"""Standard confidence-threshold cascade baseline."""

import numpy as np
from sklearn.metrics import f1_score
from .base import Baseline


class CostCascade(Baseline):
    name = "cost_cascade"

    def __init__(self, epsilon: float = 0.10):
        self.epsilon = epsilon
        self.threshold = 0.9
        self.model_order = []  # indices sorted by cost
        self.role_model_idx = None

    def fit(self, X_val, y_val, models, role_model_idx):
        self.role_model_idx = role_model_idx
        self.model_order = sorted(range(len(models)), key=lambda i: models[i].cost)
        n_classes = len(np.unique(y_val))

        # Role model quality
        rm_preds, _ = models[role_model_idx].predict(X_val)
        rm_f1 = f1_score(y_val, rm_preds, labels=range(n_classes), average=None, zero_division=0)
        rm_cost = models[role_model_idx].cost

        # Sweep thresholds, pick best speedup while maintaining quality
        best_threshold = 0.5
        best_speedup = 1.0
        for t in np.arange(0.5, 0.96, 0.05):
            preds, costs = self._run_cascade(X_val, models, t)
            method_f1 = f1_score(y_val, preds, labels=range(n_classes), average=None, zero_division=0)
            # Check epsilon-comparability
            threshold_quality = (1 - self.epsilon) * rm_f1
            violated = any(
                rm_f1[j] > 0 and method_f1[j] < threshold_quality[j]
                for j in range(n_classes)
            )
            if not violated:
                speedup = rm_cost / costs.mean() if costs.mean() > 0 else float("inf")
                if speedup > best_speedup:
                    best_speedup = speedup
                    best_threshold = t
        self.threshold = best_threshold

    def _run_cascade(self, X, models, threshold):
        n = len(X)
        preds = np.empty(n, dtype=int)
        costs = np.zeros(n, dtype=float)
        remaining = np.ones(n, dtype=bool)

        for idx in self.model_order:
            if not remaining.any():
                break
            batch_idx = np.where(remaining)[0]
            p, probs = models[idx].predict(X[batch_idx])
            costs[batch_idx] += models[idx].cost
            max_conf = probs.max(axis=1)
            exits = max_conf >= threshold
            exit_idx = batch_idx[exits]
            preds[exit_idx] = p[exits].astype(int)
            remaining[exit_idx] = False

        # Fallback to role model for anything remaining
        if remaining.any():
            batch_idx = np.where(remaining)[0]
            rm = models[self.role_model_idx]
            already_queried = self.role_model_idx == self.model_order[-1]
            if not already_queried:
                p, _ = rm.predict(X[batch_idx])
                costs[batch_idx] += rm.cost
            else:
                p, _ = rm.predict(X[batch_idx])
            preds[batch_idx] = p.astype(int)
        return preds, costs

    def classify_single(self, x, models):
        preds, costs = self._run_cascade(x, models, self.threshold)
        return int(preds[0]), float(costs[0])

    def classify(self, X, models):
        return self._run_cascade(X, models, self.threshold)
