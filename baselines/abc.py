"""Agreement-Based Cascading (Kolawole et al., TMLR 2025).

Uses ensemble agreement voting as a deferral signal: if consecutive models
in the cascade agree on the prediction, exit. Otherwise escalate.
"""

import numpy as np
from .base import Baseline


class ABC(Baseline):
    name = "abc"

    def __init__(self, agreement_threshold: int = 2, confidence_min: float = 0.5):
        self.agreement_threshold = agreement_threshold
        self.confidence_min = confidence_min
        self.model_order = []
        self.role_model_idx = None

    def fit(self, X_val, y_val, models, role_model_idx):
        self.role_model_idx = role_model_idx
        self.model_order = sorted(range(len(models)), key=lambda i: models[i].cost)

    def classify_single(self, x, models):
        agreed_pred = -1
        agree_count = 0
        total_cost = 0.0

        for idx in self.model_order:
            preds, probs = models[idx].predict(x)
            total_cost += models[idx].cost
            pred = int(preds[0])
            conf = float(np.max(probs[0]))

            if conf >= self.confidence_min and pred == agreed_pred:
                agree_count += 1
                if agree_count >= self.agreement_threshold:
                    return pred, total_cost
            else:
                agreed_pred = pred
                agree_count = 1

        # Fallback to role model
        if self.role_model_idx != self.model_order[-1]:
            preds, _ = models[self.role_model_idx].predict(x)
            total_cost += models[self.role_model_idx].cost
            return int(preds[0]), total_cost
        return agreed_pred, total_cost

    def classify(self, X, models):
        """Vectorized batch classification."""
        n = len(X)
        predictions = np.full(n, -1, dtype=int)
        costs = np.zeros(n, dtype=float)
        resolved = np.zeros(n, dtype=bool)
        agreed_preds = np.full(n, -1, dtype=int)
        agreement_counts = np.zeros(n, dtype=int)

        for idx in self.model_order:
            if not (~resolved).any():
                break
            batch_idx = np.where(~resolved)[0]
            preds, probs = models[idx].predict(X[batch_idx])
            costs[batch_idx] += models[idx].cost
            confs = np.max(probs, axis=1)

            for i_local, i_global in enumerate(batch_idx):
                pred = int(preds[i_local])
                conf = confs[i_local]

                if conf >= self.confidence_min and pred == agreed_preds[i_global]:
                    agreement_counts[i_global] += 1
                    if agreement_counts[i_global] >= self.agreement_threshold:
                        predictions[i_global] = pred
                        resolved[i_global] = True
                else:
                    agreed_preds[i_global] = pred
                    agreement_counts[i_global] = 1

        # Fallback for unresolved
        if (~resolved).any():
            batch_idx = np.where(~resolved)[0]
            rm_already_queried = self.role_model_idx == self.model_order[-1]
            preds, _ = models[self.role_model_idx].predict(X[batch_idx])
            if not rm_already_queried:
                costs[batch_idx] += models[self.role_model_idx].cost
            predictions[batch_idx] = preds.astype(int)

        return predictions, costs
