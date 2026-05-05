"""Role model baseline: always runs the most expensive model."""

import numpy as np
from .base import Baseline


class RoleModelBaseline(Baseline):
    name = "role_model"

    def __init__(self):
        self.role_model_idx = None

    def fit(self, X_val, y_val, models, role_model_idx):
        self.role_model_idx = role_model_idx

    def classify_single(self, x, models):
        model = models[self.role_model_idx]
        preds, _ = model.predict(x)
        return int(preds[0]), model.cost

    def classify(self, X, models):
        model = models[self.role_model_idx]
        preds, _ = model.predict(X)
        costs = np.full(len(X), model.cost)
        return preds.astype(int), costs
