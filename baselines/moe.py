"""Mixture of Experts baseline (white-box).

Trains a gating network that routes each input to one expert (model) in the
portfolio. Unlike NOMAD and other black-box baselines, MoE has access to all
models' predictions and the ground-truth labels at fit time, and learns the
"cheapest correct model" assignment for each input. The gating network itself
is a learned classifier optimizing aggregate loss; it provides no per-class
quality control.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from .base import Baseline


class MixtureOfExperts(Baseline):
    name = "moe"

    def __init__(self, gating: str = "mlp"):
        """
        Args:
            gating: 'logistic' for LogisticRegression, 'mlp' for MLPClassifier.
        """
        self.gating_type = gating
        self.gating_model = None
        self.model_order = []
        self.role_model_idx = None
        self.n_models = 0

    def fit(self, X_val, y_val, models, role_model_idx):
        self.role_model_idx = role_model_idx
        self.model_order = sorted(range(len(models)), key=lambda i: models[i].cost)
        self.n_models = len(models)

        # For each validation sample, find the cheapest model that predicts correctly
        # This creates the oracle routing labels for gating network training
        n = len(X_val)
        gate_labels = np.full(n, role_model_idx, dtype=int)

        # Get all model predictions at once
        all_preds = {}
        for idx in self.model_order:
            preds, _ = models[idx].predict(X_val)
            all_preds[idx] = preds.astype(int)

        # Assign each sample to the cheapest correct model
        for i in range(n):
            for idx in self.model_order:
                if all_preds[idx][i] == y_val[i]:
                    gate_labels[i] = idx
                    break

        # Train gating network: input features -> which model to use
        if self.gating_type == "mlp":
            self.gating_model = MLPClassifier(
                hidden_layer_sizes=(64, 32), max_iter=200,
                early_stopping=True, random_state=42,
            )
        else:
            self.gating_model = LogisticRegression(
                max_iter=500, random_state=42,
            )

        self.gating_model.fit(X_val, gate_labels)

    def classify_single(self, x, models):
        gate_pred = self.gating_model.predict(x)
        selected_idx = int(gate_pred[0])

        # Ensure valid model index
        if selected_idx < 0 or selected_idx >= self.n_models:
            selected_idx = self.role_model_idx

        preds, _ = models[selected_idx].predict(x)
        return int(preds[0]), models[selected_idx].cost

    def classify(self, X, models):
        """Vectorized: gate all inputs, then batch-predict per selected model."""
        n = len(X)
        gate_preds = self.gating_model.predict(X)
        predictions = np.empty(n, dtype=int)
        costs = np.empty(n, dtype=float)

        # Group inputs by selected model for batch prediction
        for idx in range(self.n_models):
            mask = gate_preds == idx
            if not mask.any():
                continue
            preds, _ = models[idx].predict(X[mask])
            predictions[mask] = preds.astype(int)
            costs[mask] = models[idx].cost

        # Handle any invalid gate predictions
        invalid = (gate_preds < 0) | (gate_preds >= self.n_models)
        if invalid.any():
            preds, _ = models[self.role_model_idx].predict(X[invalid])
            predictions[invalid] = preds.astype(int)
            costs[invalid] = models[self.role_model_idx].cost

        return predictions, costs
