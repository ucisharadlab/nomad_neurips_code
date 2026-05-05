"""Cheapest model baseline: always runs the cheapest model in the portfolio."""

import numpy as np
from .base import Baseline


class CheapestModelBaseline(Baseline):
    name = "cheapest_model"

    def __init__(self):
        self.cheapest_idx = None

    def fit(self, X_val, y_val, models, role_model_idx):
        self.cheapest_idx = int(np.argmin([m.cost for m in models]))

    def classify_single(self, x, models):
        model = models[self.cheapest_idx]
        preds, _ = model.predict(x)
        return int(preds[0]), model.cost

    def classify(self, X, models):
        model = models[self.cheapest_idx]
        preds, _ = model.predict(X)
        costs = np.full(len(X), model.cost)
        return preds.astype(int), costs
