"""Trust or Escalate baseline: cascaded selective classification with binomial UCB guarantees.

Based on: Jung et al., "Trust or Escalate: LLM Judges with Provable Guarantees
for Human Agreement", ICLR 2025 (Oral).

Calibrates per-model confidence thresholds using binomial upper confidence bounds
on the selective risk. Each model in the cascade is calibrated on the residual
samples not claimed by earlier (cheaper) models.

Guarantee: marginal (not per-class). Selective risk <= alpha with probability >= 1 - delta.
"""

import numpy as np
from scipy.stats import binom
from scipy.optimize import brentq
from .base import Baseline


class TrustOrEscalate(Baseline):
    name = "trust_or_escalate"

    def __init__(self, alpha: float = 0.10, delta: float = 0.10,
                 n_lambdas: int = 5000, min_samples: int = 30):
        self.alpha = alpha      # target error rate upper bound
        self.delta = delta      # confidence tolerance
        self.n_lambdas = n_lambdas
        self.min_samples = min_samples
        self.model_order = []
        self.role_model_idx = None
        self.thresholds = {}    # model_idx -> calibrated lambda

    def fit(self, X_val, y_val, models, role_model_idx):
        self.role_model_idx = role_model_idx
        self.model_order = sorted(range(len(models)), key=lambda i: models[i].cost)

        n = len(X_val)
        claimed = np.zeros(n, dtype=bool)

        # Get predictions and max-softmax confidence for each model
        model_preds = {}
        model_confs = {}
        for idx in self.model_order:
            preds, probs = models[idx].predict(X_val)
            model_preds[idx] = preds
            model_confs[idx] = np.max(probs, axis=1)

        # Sequential calibration: each model gets the residual
        for idx in self.model_order:
            residual = ~claimed
            if residual.sum() < self.min_samples:
                # Not enough residual samples to calibrate; skip this model
                self.thresholds[idx] = 1.1  # effectively never triggers
                continue

            confs = model_confs[idx][residual]
            preds = model_preds[idx][residual]
            labels = y_val[residual]

            lam = self._calibrate_threshold(confs, preds, labels)
            self.thresholds[idx] = lam

            # Mark samples claimed by this model
            full_confs = model_confs[idx]
            claimed |= (full_confs >= lam) & (~claimed)

    def _calibrate_threshold(self, confs, preds, labels):
        """Find lowest threshold where binomial UCB on selective risk <= alpha."""
        lambdas = np.linspace(0, 1, self.n_lambdas)

        # Filter to thresholds with enough samples
        valid_lambdas = []
        for lam in lambdas:
            if np.sum(confs >= lam) >= self.min_samples:
                valid_lambdas.append(lam)
        if not valid_lambdas:
            return 1.1  # no valid threshold found

        valid_lambdas = np.array(valid_lambdas)

        # Scan from highest to lowest (same as original: find infimum where UCB <= alpha)
        best_lam = valid_lambdas[-1]
        for lam in reversed(valid_lambdas):
            ucb = self._selective_risk_ucb(confs, preds, labels, lam)
            if ucb > self.alpha:
                break
            best_lam = lam

        return best_lam

    def _selective_risk_ucb(self, confs, preds, labels, lam):
        """Binomial upper confidence bound on selective risk at threshold lam."""
        mask = confs >= lam
        n_sel = mask.sum()
        if n_sel < 1:
            return 1.0

        n_errors = (preds[mask] != labels[mask]).sum()
        risk_hat = n_errors / n_sel

        # Clopper-Pearson upper bound: find r s.t. P(Bin(n, r) <= n_errors) = delta
        if n_errors == n_sel:
            return 1.0
        try:
            ucb = brentq(
                lambda r: binom.cdf(n_errors, n_sel, r) - self.delta,
                0, 0.9999
            )
        except ValueError:
            ucb = 1.0
        return ucb

    def classify_single(self, x, models):
        total_cost = 0.0
        for idx in self.model_order:
            preds, probs = models[idx].predict(x)
            total_cost += models[idx].cost
            conf = np.max(probs[0])
            if conf >= self.thresholds.get(idx, 1.1):
                return int(preds[0]), total_cost
        # No model claimed it — fall back to role model if not already queried
        if self.role_model_idx not in [idx for idx in self.model_order if self.thresholds.get(idx, 1.1) <= 1.0]:
            preds, _ = models[self.role_model_idx].predict(x)
            total_cost += models[self.role_model_idx].cost
        return int(preds[0]), total_cost

    def classify(self, X, models):
        """Batch classification — vectorized for speed."""
        n = len(X)
        predictions = np.full(n, -1, dtype=int)
        costs = np.zeros(n, dtype=float)
        assigned = np.zeros(n, dtype=bool)

        for idx in self.model_order:
            # Only run on unassigned samples
            remaining = ~assigned
            if not remaining.any():
                break

            preds, probs = models[idx].predict(X[remaining])
            costs[remaining] += models[idx].cost
            confs = np.max(probs, axis=1)

            threshold = self.thresholds.get(idx, 1.1)
            exits = confs >= threshold

            # Map back to full array
            remaining_indices = np.where(remaining)[0]
            exit_indices = remaining_indices[exits]
            predictions[exit_indices] = preds[exits].astype(int)
            assigned[exit_indices] = True

        # Fallback: unassigned samples get role model prediction
        # (role model was already queried as part of the cascade, so cost is already counted
        #  if it's in model_order — just assign its prediction)
        still_unassigned = ~assigned
        if still_unassigned.any():
            rm_idx = self.role_model_idx
            rm_preds, _ = models[rm_idx].predict(X[still_unassigned])
            predictions[still_unassigned] = rm_preds.astype(int)
            # Add role model cost only if not already in the cascade
            if rm_idx not in self.model_order:
                costs[still_unassigned] += models[rm_idx].cost

        return predictions, costs
