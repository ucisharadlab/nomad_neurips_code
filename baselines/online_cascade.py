"""Online Cascade Learning baseline (Nie et al.)."""

import numpy as np
from .base import Baseline


class OnlineCascade(Baseline):
    name = "online_cascade"

    def __init__(self, learning_rate: float = 0.01):
        self.lr = learning_rate
        self.model_order = []
        self.role_model_idx = None
        self.thresholds = {}  # model_idx -> deferral threshold
        self.online_accs = {}  # model_idx -> running accuracy estimate

    def fit(self, X_val, y_val, models, role_model_idx):
        self.role_model_idx = role_model_idx
        self.model_order = sorted(range(len(models)), key=lambda i: models[i].cost)

        # Initialize thresholds from validation set
        for idx in self.model_order[:-1]:
            preds, probs = models[idx].predict(X_val)
            acc = (preds == y_val).mean()
            self.online_accs[idx] = acc
            # Higher accuracy -> lower threshold (more willing to exit early)
            # Threshold on max softmax probability
            correct_mask = preds == y_val
            if correct_mask.sum() > 0:
                correct_confs = np.max(probs[correct_mask], axis=1)
                # Set threshold at a percentile of correct predictions' confidence
                self.thresholds[idx] = np.percentile(correct_confs, 25)
            else:
                self.thresholds[idx] = 1.0  # never exit

    def classify_single(self, x, models):
        total_cost = 0.0
        for idx in self.model_order:
            preds, probs = models[idx].predict(x)
            total_cost += models[idx].cost
            if idx == self.model_order[-1]:
                return int(preds[0]), total_cost
            conf = np.max(probs[0])
            if conf >= self.thresholds[idx]:
                return int(preds[0]), total_cost
        return int(preds[0]), total_cost

    def classify(self, X, models):
        """Online classification: updates thresholds as inputs arrive."""
        preds_out = np.empty(len(X), dtype=int)
        costs_out = np.empty(len(X), dtype=float)

        for i in range(len(X)):
            x = X[i:i+1]
            total_cost = 0.0
            exited_idx = None
            pred = None

            for idx in self.model_order:
                p, probs = models[idx].predict(x)
                total_cost += models[idx].cost
                if idx == self.model_order[-1]:
                    pred = int(p[0])
                    exited_idx = idx
                    break
                conf = np.max(probs[0])
                if conf >= self.thresholds[idx]:
                    pred = int(p[0])
                    exited_idx = idx
                    # Online update: compare with role model's prediction
                    rm_pred, _ = models[self.role_model_idx].predict(x)
                    agreement = int(pred == int(rm_pred[0]))
                    # Update running accuracy
                    old_acc = self.online_accs[idx]
                    self.online_accs[idx] = old_acc + self.lr * (agreement - old_acc)
                    # Adjust threshold: lower if accurate, raise if not
                    if agreement:
                        self.thresholds[idx] -= self.lr * 0.01
                    else:
                        self.thresholds[idx] += self.lr * 0.05
                    self.thresholds[idx] = np.clip(self.thresholds[idx], 0.3, 0.99)
                    break

            preds_out[i] = pred
            costs_out[i] = total_cost

        return preds_out, costs_out
