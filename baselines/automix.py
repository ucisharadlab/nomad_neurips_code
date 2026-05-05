"""AutoMix-inspired baseline: entropy-based self-verification cascade."""

import numpy as np
from sklearn.metrics import f1_score
from .base import Baseline


class AutoMix(Baseline):
    name = "automix"

    def __init__(self, epsilon: float = 0.10):
        self.epsilon = epsilon
        self.model_order = []
        self.role_model_idx = None
        self.entropy_thresholds = {}  # model_idx -> threshold

    def fit(self, X_val, y_val, models, role_model_idx):
        self.role_model_idx = role_model_idx
        self.model_order = sorted(range(len(models)), key=lambda i: models[i].cost)
        n_classes = len(np.unique(y_val))

        # Role model quality
        rm_preds, _ = models[role_model_idx].predict(X_val)
        rm_f1 = f1_score(y_val, rm_preds, labels=range(n_classes), average=None, zero_division=0)
        rm_cost = models[role_model_idx].cost

        # Tune per-model entropy thresholds
        for idx in self.model_order[:-1]:
            _, probs = models[idx].predict(X_val)
            entropies = self._entropy(probs)

            best_thresh = 0.0
            best_speedup = 1.0
            for t in np.linspace(0, np.log(n_classes), 20):
                preds, costs = self._simulate(X_val, y_val, models, {idx: t})
                method_f1 = f1_score(y_val, preds, labels=range(n_classes), average=None, zero_division=0)
                threshold_quality = (1 - self.epsilon) * rm_f1
                violated = any(
                    rm_f1[j] > 0 and method_f1[j] < threshold_quality[j]
                    for j in range(n_classes)
                )
                if not violated:
                    speedup = rm_cost / costs.mean() if costs.mean() > 0 else float("inf")
                    if speedup > best_speedup:
                        best_speedup = speedup
                        best_thresh = t
            self.entropy_thresholds[idx] = best_thresh

    def _simulate(self, X_val, y_val, models, thresholds):
        """Simulate cascade with given entropy thresholds (vectorized)."""
        n = len(X_val)
        preds = np.empty(n, dtype=int)
        costs = np.zeros(n, dtype=float)
        remaining = np.ones(n, dtype=bool)  # which samples still need a prediction

        for idx in self.model_order:
            if not remaining.any():
                break
            batch = X_val[remaining]
            p, probs = models[idx].predict(batch)
            costs[remaining] += models[idx].cost

            if idx in thresholds:
                ent = self._entropy(probs)
                exits = ent <= thresholds[idx]
                # Map back to original indices
                orig_idx = np.where(remaining)[0]
                exit_idx = orig_idx[exits]
                preds[exit_idx] = p[exits].astype(int)
                remaining[exit_idx] = False
            elif idx == self.model_order[-1]:
                preds[remaining] = p.astype(int)
                remaining[:] = False

        # Fallback for anything still remaining
        if remaining.any():
            preds[remaining] = p[remaining].astype(int) if len(p) == remaining.sum() else 0
        return preds, costs

    @staticmethod
    def _entropy(probs):
        """Compute entropy of each row in probability matrix."""
        p = np.clip(probs, 1e-10, 1.0)
        return -np.sum(p * np.log(p), axis=1)

    def classify_single(self, x, models):
        total_cost = 0.0
        for idx in self.model_order:
            preds, probs = models[idx].predict(x)
            total_cost += models[idx].cost
            if idx in self.entropy_thresholds:
                ent = self._entropy(probs)[0]
                if ent <= self.entropy_thresholds[idx]:
                    return int(preds[0]), total_cost
            elif idx == self.model_order[-1]:
                return int(preds[0]), total_cost
        return int(preds[0]), total_cost

    def classify(self, X, models):
        return self._simulate(X, None, models, self.entropy_thresholds)
