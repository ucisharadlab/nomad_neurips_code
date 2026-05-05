"""Dekoninck et al. unified cascade-routing baseline."""

import numpy as np
from sklearn.metrics import f1_score
from .base import Baseline


class CascadeRouting(Baseline):
    name = "cascade_routing"

    def __init__(self, epsilon: float = 0.10):
        self.epsilon = epsilon
        self.model_order = []
        self.role_model_idx = None
        self.thresholds = {}  # model_idx -> optimal confidence threshold

    def fit(self, X_val, y_val, models, role_model_idx):
        self.role_model_idx = role_model_idx
        self.model_order = sorted(range(len(models)), key=lambda i: models[i].cost)
        n_classes = len(np.unique(y_val))

        # Role model quality
        rm_preds, _ = models[role_model_idx].predict(X_val)
        rm_f1 = f1_score(y_val, rm_preds, labels=range(n_classes), average=None, zero_division=0)
        rm_cost = models[role_model_idx].cost

        # Jointly optimize per-model thresholds on cost-accuracy Pareto frontier
        # Greedy: tune each model's threshold sequentially (cheapest first)
        current_thresholds = {}
        for idx in self.model_order[:-1]:
            best_thresh = 1.0  # default: never exit (pass to next)
            best_speedup = 1.0
            for t in np.arange(0.5, 0.99, 0.025):
                candidate = {**current_thresholds, idx: t}
                preds, costs = self._simulate(X_val, models, candidate)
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
            current_thresholds[idx] = best_thresh
        self.thresholds = current_thresholds

    def _simulate(self, X, models, thresholds):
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

            if idx in thresholds:
                max_conf = probs.max(axis=1)
                exits = max_conf >= thresholds[idx]
                exit_idx = batch_idx[exits]
                preds[exit_idx] = p[exits].astype(int)
                remaining[exit_idx] = False
            elif idx == self.model_order[-1]:
                preds[batch_idx] = p.astype(int)
                remaining[batch_idx] = False

        if remaining.any():
            batch_idx = np.where(remaining)[0]
            preds[batch_idx] = 0
        return preds, costs

    def classify_single(self, x, models):
        total_cost = 0.0
        for idx in self.model_order:
            preds, probs = models[idx].predict(x)
            total_cost += models[idx].cost
            if idx in self.thresholds and np.max(probs[0]) >= self.thresholds[idx]:
                return int(preds[0]), total_cost
            if idx == self.model_order[-1]:
                return int(preds[0]), total_cost
        return int(preds[0]), total_cost

    def classify(self, X, models):
        return self._simulate(X, models, self.thresholds)
