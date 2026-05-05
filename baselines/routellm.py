"""RouteLLM-inspired baseline: pairwise logistic regression routers."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from .base import Baseline


class RouteLLM(Baseline):
    name = "routellm"

    def __init__(self):
        self.model_order = []
        self.role_model_idx = None
        self.routers = {}  # (cheap_idx, expensive_idx) -> router

    def fit(self, X_val, y_val, models, role_model_idx):
        self.role_model_idx = role_model_idx
        self.model_order = sorted(range(len(models)), key=lambda i: models[i].cost)

        # Train pairwise routers: for consecutive pairs in cost order
        for i in range(len(self.model_order) - 1):
            cheap_idx = self.model_order[i]
            expensive_idx = self.model_order[i + 1]

            cheap_preds, _ = models[cheap_idx].predict(X_val)
            exp_preds, _ = models[expensive_idx].predict(X_val)

            # Label: 1 if expensive is better (cheap wrong, expensive right)
            # 0 if cheap is sufficient (cheap correct or both wrong)
            cheap_correct = cheap_preds == y_val
            exp_correct = exp_preds == y_val
            labels = (~cheap_correct & exp_correct).astype(int)

            router = LogisticRegression(max_iter=1000, random_state=42)
            router.fit(X_val, labels)
            self.routers[(cheap_idx, expensive_idx)] = router

    def classify_single(self, x, models):
        total_cost = 0.0
        for i, idx in enumerate(self.model_order):
            preds, _ = models[idx].predict(x)
            total_cost += models[idx].cost
            # Last model: always accept
            if i == len(self.model_order) - 1:
                return int(preds[0]), total_cost
            # Ask router: should we escalate?
            next_idx = self.model_order[i + 1]
            router = self.routers[(idx, next_idx)]
            escalate = router.predict(x)[0]
            if not escalate:
                return int(preds[0]), total_cost
        return int(preds[0]), total_cost
