"""Main NOMAD cascade orchestration."""

import numpy as np
import time
from dataclasses import dataclass, field
from nomad.confusion import ConfusionAnalyzer, ModelWrapper
from nomad.selection import ModelSelector
from nomad.safety import ChainSafetyChecker
from typing import Literal


@dataclass
class CascadeResult:
    prediction: int
    chain: list[int] = field(default_factory=list)
    total_cost: float = 0.0
    used_fallback: bool = False


class NomadCascade:
    """NOMAD: cost-optimal model cascade with quality guarantees."""

    def __init__(
        self,
        models: list[ModelWrapper],
        role_model_idx: int,
        epsilon: float = 0.10,
        safety_scope: Literal["per_class", "global"] = "per_class",
        estimation_mode: Literal["conservative", "relaxed"] = "relaxed",
        pac_delta: float | None = 0.05,
        dynamic_reorder: bool = True,
    ):
        self.models = models
        self.role_model_idx = role_model_idx
        self.epsilon = epsilon
        self.safety_scope = safety_scope
        self.estimation_mode = estimation_mode
        self.pac_delta = pac_delta
        # When False, the cascade visits non-role models strictly in
        # cheap-to-expensive order (still chain-safety filtered) instead of
        # using per-input utility selection. This is the fixed-cascade
        # ablation discussed in the paper.
        self.dynamic_reorder = dynamic_reorder

        # Populated by fit()
        self.n_classes: int = 0
        self.confusion_matrices: dict[int, np.ndarray] = {}
        self.exit_classes: dict[int, set[int]] = {}
        self.passthrough_probs: dict[int, dict[int, float]] = {}
        self.role_model_quality: np.ndarray = np.array([])
        self.class_dist: np.ndarray = np.array([])
        self.costs: list[float] = []
        self.analyzer: ConfusionAnalyzer | None = None
        self.safety_checker: ChainSafetyChecker | None = None

    def _next_model(self, available: list[int], belief: np.ndarray) -> int | None:
        """Pick the next model to evaluate. Honours `dynamic_reorder`."""
        if not available:
            return None
        if self.dynamic_reorder:
            return ModelSelector.select_next_model(
                available, self.exit_classes, belief, self.costs
            )
        # Fixed order: cheapest available, ties broken by index.
        return min(available, key=lambda i: (self.costs[i], i))

    def fit(self, X_val: np.ndarray, y_val: np.ndarray):
        """Offline phase: compute confusion matrices, exit classes, passthrough probs."""
        self.n_classes = len(np.unique(y_val))
        self.analyzer = ConfusionAnalyzer(self.n_classes, self.epsilon)

        # Class distribution
        class_counts = np.bincount(y_val, minlength=self.n_classes).astype(float)
        self.class_dist = class_counts / class_counts.sum()

        # Confusion matrices for all models
        for i, model in enumerate(self.models):
            self.confusion_matrices[i] = self.analyzer.compute_confusion_matrix(
                model, X_val, y_val
            )

        # Per-class F1 for all models
        model_f1s = {}
        for i, cm in self.confusion_matrices.items():
            model_f1s[i] = self.analyzer.per_class_f1_weighted(cm, class_counts)

        # Role model quality
        self.role_model_quality = model_f1s[self.role_model_idx]

        # Exit classes for each model
        for i in range(len(self.models)):
            self.exit_classes[i] = self.analyzer.compute_exit_classes(
                model_f1s[i], self.role_model_quality
            )

        # Passthrough probabilities
        for i, cm in self.confusion_matrices.items():
            self.passthrough_probs[i] = self.analyzer.compute_passthrough_probs(
                cm, self.exit_classes[i]
            )

        # Costs
        self.costs = [m.cost for m in self.models]

        # Apply PAC correction to exit classes if pac_delta is set
        if self.pac_delta is not None:
            n_val_per_class = np.bincount(y_val, minlength=self.n_classes)
            n_models = len(self.models)
            for i in range(n_models):
                corrected_exits = set()
                for j in self.exit_classes[i]:
                    n_j = n_val_per_class[j]
                    if n_j == 0:
                        continue
                    # Wilson score interval LCB (tighter than Hoeffding for [0,1] quantities)
                    # Union bound over all exit class decisions (models × classes)
                    alpha = self.pac_delta / (n_models * self.n_classes)
                    from scipy.stats import norm
                    z = norm.ppf(1 - alpha / 2)
                    p_hat = model_f1s[i][j]
                    # Wilson LCB
                    denom = 1 + z**2 / n_j
                    center = (p_hat + z**2 / (2 * n_j)) / denom
                    width = z * np.sqrt(p_hat * (1 - p_hat) / n_j + z**2 / (4 * n_j**2)) / denom
                    f1_lcb = center - width

                    threshold_j = (1 - self.epsilon) * self.role_model_quality[j]
                    if self.role_model_quality[j] == 0 or f1_lcb >= threshold_j:
                        corrected_exits.add(j)
                self.exit_classes[i] = corrected_exits

            # Recompute passthrough probs with corrected exit classes
            for i, cm in self.confusion_matrices.items():
                self.passthrough_probs[i] = self.analyzer.compute_passthrough_probs(
                    cm, self.exit_classes[i]
                )

        # Safety checker
        n_val_per_class = np.bincount(y_val, minlength=self.n_classes)
        self.safety_checker = ChainSafetyChecker(
            scope=self.safety_scope,
            estimation=self.estimation_mode,
            pac_delta=self.pac_delta,
            n_models=len(self.models),
            n_classes=self.n_classes,
            n_val_per_class=n_val_per_class,
            model_f1s=model_f1s,
        )

    def predict_single(self, x: np.ndarray) -> CascadeResult:
        """Process one input through the cascade."""
        current_belief = self.class_dist.copy()
        available = list(range(len(self.models)))
        available.remove(self.role_model_idx)  # Role model is fallback, not in pool
        chain: list[int] = []
        total_cost = 0.0

        while available:
            sel_idx = self._next_model(available, current_belief)
            if sel_idx is None:
                break

            available.remove(sel_idx)

            # Check chain safety
            if not self.safety_checker.check_chain_safety(
                chain,
                sel_idx,
                self.exit_classes,
                self.passthrough_probs,
                self.role_model_quality,
                self.class_dist,
                self.epsilon,
            ):
                continue

            # Execute model
            x_input = x.reshape(1, -1) if x.ndim == 1 else x
            preds, probs = self.models[sel_idx].predict(x_input)
            pred = int(preds[0])
            prob_vec = probs[0]

            chain.append(sel_idx)
            total_cost += self.costs[sel_idx]

            # Exit or continue
            if pred in self.exit_classes[sel_idx]:
                return CascadeResult(
                    prediction=pred,
                    chain=chain,
                    total_cost=total_cost,
                    used_fallback=False,
                )

            # Update beliefs
            current_belief = ModelSelector.update_beliefs(
                current_belief, prob_vec, self.exit_classes[sel_idx]
            )

        # Fallback to role model
        x_input = x.reshape(1, -1) if x.ndim == 1 else x
        preds, _ = self.models[self.role_model_idx].predict(x_input)
        total_cost += self.costs[self.role_model_idx]
        chain.append(self.role_model_idx)

        return CascadeResult(
            prediction=int(preds[0]),
            chain=chain,
            total_cost=total_cost,
            used_fallback=True,
        )

    def predict(
        self, X: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, list[CascadeResult]]:
        """Batch prediction (vectorized). Returns (predictions, costs, cascade_results)."""
        n = len(X)
        predictions = np.zeros(n, dtype=int)
        costs = np.zeros(n)
        chains = [[] for _ in range(n)]
        used_fallback = np.ones(n, dtype=bool)
        remaining = np.ones(n, dtype=bool)

        # Build the safe chain order once (same for all inputs)
        available = list(range(len(self.models)))
        available.remove(self.role_model_idx)
        safe_chain = []
        chain_so_far = []
        tried = set()
        while available:
            sel_idx = self._next_model(available, self.class_dist)
            if sel_idx is None:
                break
            available.remove(sel_idx)
            tried.add(sel_idx)
            if self.safety_checker.check_chain_safety(
                chain_so_far, sel_idx, self.exit_classes,
                self.passthrough_probs, self.role_model_quality,
                self.class_dist, self.epsilon,
            ):
                chain_so_far.append(sel_idx)
                safe_chain.append(sel_idx)

        # Process all inputs through the safe chain in batch
        for m_idx in safe_chain:
            if not remaining.any():
                break
            batch_idx = np.where(remaining)[0]
            X_batch = X[batch_idx]
            preds_batch, probs_batch = self.models[m_idx].predict(X_batch)
            costs[batch_idx] += self.costs[m_idx]

            # Check which inputs exit at this model
            for i_local, i_global in enumerate(batch_idx):
                chains[i_global].append(m_idx)
                pred = int(preds_batch[i_local])
                if pred in self.exit_classes[m_idx]:
                    predictions[i_global] = pred
                    used_fallback[i_global] = False
                    remaining[i_global] = False

        # Fallback: remaining inputs go to role model
        if remaining.any():
            batch_idx = np.where(remaining)[0]
            X_batch = X[batch_idx]
            preds_batch, _ = self.models[self.role_model_idx].predict(X_batch)
            costs[batch_idx] += self.costs[self.role_model_idx]
            for i_local, i_global in enumerate(batch_idx):
                predictions[i_global] = int(preds_batch[i_local])
                chains[i_global].append(self.role_model_idx)

        results = [
            CascadeResult(
                prediction=int(predictions[i]),
                chain=chains[i],
                total_cost=float(costs[i]),
                used_fallback=bool(used_fallback[i]),
            )
            for i in range(n)
        ]
        return predictions, costs, results
