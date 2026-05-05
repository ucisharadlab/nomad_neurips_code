"""FrugalGPT-inspired baseline: scorer-guided cascade."""

import numpy as np
from sklearn.neural_network import MLPClassifier
from .base import Baseline


class FrugalGPT(Baseline):
    name = "frugalgpt"

    def __init__(self):
        self.model_order = []
        self.role_model_idx = None
        self.scorers = {}  # model_idx -> trained scorer

    def fit(self, X_val, y_val, models, role_model_idx):
        self.role_model_idx = role_model_idx
        self.model_order = sorted(range(len(models)), key=lambda i: models[i].cost)

        # Train a scorer per model: predicts whether model's answer is correct
        for idx in self.model_order[:-1]:  # no scorer for last (role) model
            preds, probs = models[idx].predict(X_val)
            correct = (preds == y_val).astype(int)
            # Features: model's output probabilities
            scorer = MLPClassifier(
                hidden_layer_sizes=(32,), max_iter=500, random_state=42
            )
            scorer.fit(probs, correct)
            self.scorers[idx] = scorer

    def classify_single(self, x, models):
        total_cost = 0.0
        for idx in self.model_order:
            preds, probs = models[idx].predict(x)
            total_cost += models[idx].cost
            # Last model in order: always accept
            if idx == self.model_order[-1]:
                return int(preds[0]), total_cost
            # Ask scorer if we should accept
            scorer = self.scorers[idx]
            accept = scorer.predict(probs)[0]
            if accept:
                return int(preds[0]), total_cost
        # Fallback (shouldn't reach here)
        return int(preds[0]), total_cost
