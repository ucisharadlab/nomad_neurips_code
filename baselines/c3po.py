"""C3PO-inspired baseline: conformal prediction cascade."""

import numpy as np
from .base import Baseline


class C3PO(Baseline):
    name = "c3po"

    def __init__(self, alpha: float = 0.10):
        self.alpha = alpha  # miscoverage level
        self.model_order = []
        self.role_model_idx = None
        self.conformal_quantiles = {}  # model_idx -> quantile threshold

    def fit(self, X_val, y_val, models, role_model_idx):
        self.role_model_idx = role_model_idx
        self.model_order = sorted(range(len(models)), key=lambda i: models[i].cost)

        # Compute conformal scores per model
        for idx in self.model_order:
            _, probs = models[idx].predict(X_val)
            # Conformal score: 1 - probability of true class
            scores = 1.0 - probs[np.arange(len(y_val)), y_val]
            # Quantile for coverage guarantee: ceil((n+1)(1-alpha)) / n
            n = len(scores)
            q_level = np.ceil((n + 1) * (1 - self.alpha)) / n
            q_level = min(q_level, 1.0)
            self.conformal_quantiles[idx] = np.quantile(scores, q_level)

    def classify_single(self, x, models):
        total_cost = 0.0
        for idx in self.model_order:
            preds, probs = models[idx].predict(x)
            total_cost += models[idx].cost
            # Check if prediction set has size 1 (confident)
            # Prediction set: classes with score <= quantile, i.e., prob >= 1 - quantile
            threshold = 1.0 - self.conformal_quantiles[idx]
            pred_set_size = np.sum(probs[0] >= threshold)
            if pred_set_size == 1:
                return int(preds[0]), total_cost
            # Last model: accept regardless
            if idx == self.model_order[-1]:
                return int(preds[0]), total_cost
        return int(preds[0]), total_cost
