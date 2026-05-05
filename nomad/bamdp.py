"""Bayes-Adaptive MDP cascade with Thompson Sampling."""

import numpy as np
from dataclasses import dataclass, field
from typing import Callable, Literal
from nomad.confusion import ConfusionAnalyzer, ModelWrapper
from nomad.selection import ModelSelector
from nomad.safety import ChainSafetyChecker


@dataclass
class EpochResult:
    epoch_idx: int
    n_events: int
    predictions: np.ndarray
    costs: np.ndarray
    n_oracle_calls: int  # fallthroughs + verifications
    n_verifications: int  # just the paid verifications
    avg_cost: float
    # If ground truth available:
    macro_f1: float | None = None
    n_violations: int | None = None
    violated_classes: list[int] | None = None


class BayesAdaptiveCascade:
    """NOMAD cascade with Bayesian posterior over confusion matrices and Thompson Sampling.

    Each epoch: sample CMs from Dirichlet posteriors -> compute exit classes ->
    build greedy cascade -> route inputs. Posteriors update from fallthrough
    (free) and optional verification (paid) observations.
    """

    def __init__(
        self,
        models: list[ModelWrapper],
        role_model_idx: int,
        epsilon: float,
        n_classes: int,
        alpha_0: float = 1.0,
        epoch_size: int = 100,
        oracle_mode: Literal["role_model", "ground_truth"] = "role_model",
        safety_scope: Literal["per_class", "global"] = "global",
        estimation_mode: Literal["conservative", "relaxed"] = "relaxed",
    ):
        self.models = models
        self.role_model_idx = role_model_idx
        self.epsilon = epsilon
        self.n_classes = n_classes
        self.alpha_0 = alpha_0
        self.epoch_size = epoch_size
        self.oracle_mode = oracle_mode
        self.safety_scope = safety_scope
        self.estimation_mode = estimation_mode

        self.costs = [m.cost for m in models]
        self.analyzer = ConfusionAnalyzer(n_classes, epsilon)

        # Dirichlet posteriors: phi[model_idx] = K x K array of alpha counts
        self.phi: dict[int, np.ndarray] = {}
        for i in range(len(models)):
            self.phi[i] = np.full((n_classes, n_classes), alpha_0)

    def process_stream(
        self,
        X: np.ndarray,
        y: np.ndarray | None = None,
        callback: Callable[[int, EpochResult], None] | None = None,
    ) -> list[EpochResult]:
        """Process entire stream epoch by epoch.

        Args:
            X: Input features, shape (N, D).
            y: Ground truth labels (used if oracle_mode='ground_truth').
            callback: Called after each epoch with (epoch_idx, epoch_result).

        Returns:
            List of EpochResult, one per epoch.
        """
        n = len(X)
        results = []

        for epoch_idx, start in enumerate(range(0, n, self.epoch_size)):
            end = min(start + self.epoch_size, n)
            X_epoch = X[start:end]
            y_epoch = y[start:end] if y is not None else None

            epoch_result = self._process_epoch(epoch_idx, X_epoch, y_epoch)
            results.append(epoch_result)

            if callback is not None:
                callback(epoch_idx, epoch_result)

        return results

    def _process_epoch(
        self, epoch_idx: int, X_epoch: np.ndarray, y_epoch: np.ndarray | None
    ) -> EpochResult:
        """Single epoch: sample CMs -> compute exit classes -> route inputs."""
        n_events = len(X_epoch)

        # 1. Sample confusion matrices from Dirichlet posteriors
        sampled_cms = self._sample_cms()

        # 2. Compute class distribution from posterior (uniform as proxy)
        class_counts = self.phi[self.role_model_idx].sum(axis=1)
        total = class_counts.sum()
        class_dist = class_counts / total if total > 0 else np.ones(self.n_classes) / self.n_classes

        # 3. Per-class F1 from sampled CMs
        model_f1s = {}
        for i, cm in sampled_cms.items():
            model_f1s[i] = ConfusionAnalyzer.per_class_f1_weighted(cm, class_counts)

        role_model_quality = model_f1s[self.role_model_idx]

        # 4. Exit classes per model
        exit_classes: dict[int, set[int]] = {}
        for i in range(len(self.models)):
            exit_classes[i] = self.analyzer.compute_exit_classes(
                model_f1s[i], role_model_quality
            )

        # 5. Passthrough probabilities per model
        passthrough_probs: dict[int, dict[int, float]] = {}
        for i, cm in sampled_cms.items():
            passthrough_probs[i] = ConfusionAnalyzer.compute_passthrough_probs(
                cm, exit_classes[i]
            )

        # 6. Safety checker for this epoch
        # Use class counts from posterior as proxy for validation counts
        n_val_per_class = class_counts.astype(int)
        safety_checker = ChainSafetyChecker(
            scope=self.safety_scope,
            estimation=self.estimation_mode,
            n_models=len(self.models),
            n_classes=self.n_classes,
            n_val_per_class=n_val_per_class,
        )

        # 7. Route each input through greedy cascade
        predictions = np.zeros(n_events, dtype=int)
        costs_arr = np.zeros(n_events)
        n_oracle_calls = 0
        n_verifications = 0

        for idx in range(n_events):
            x = X_epoch[idx]
            y_true = y_epoch[idx] if y_epoch is not None else None

            pred, cost, trajectory, fell_through = self._route_single(
                x, exit_classes, passthrough_probs, role_model_quality,
                class_dist, safety_checker,
            )
            predictions[idx] = pred
            costs_arr[idx] = cost

            if fell_through:
                # Fallthrough: oracle ran, free posterior update
                oracle_label = self._get_oracle_label(x, y_true)
                n_oracle_calls += 1
                for m_idx, pred_class in trajectory:
                    self._update_posterior(m_idx, oracle_label, pred_class)
            else:
                # Exited early: maybe verify
                exit_model_idx, exit_pred = trajectory[-1]
                if self._should_verify(exit_model_idx, exit_pred):
                    oracle_label = self._get_oracle_label(x, y_true)
                    n_oracle_calls += 1
                    n_verifications += 1
                    for m_idx, pred_class in trajectory:
                        self._update_posterior(m_idx, oracle_label, pred_class)

        # Build result
        avg_cost = float(costs_arr.mean())
        macro_f1 = None
        n_violations = None
        violated_classes = None

        if y_epoch is not None:
            from sklearn.metrics import f1_score
            pcf1 = f1_score(
                y_epoch, predictions,
                labels=range(self.n_classes), average=None, zero_division=0,
            )
            macro_f1 = float(pcf1.mean())
            threshold = (1 - self.epsilon) * role_model_quality
            violated_classes = [
                j for j in range(self.n_classes)
                if role_model_quality[j] > 0 and pcf1[j] < threshold[j]
            ]
            n_violations = len(violated_classes)

        return EpochResult(
            epoch_idx=epoch_idx,
            n_events=n_events,
            predictions=predictions,
            costs=costs_arr,
            n_oracle_calls=n_oracle_calls,
            n_verifications=n_verifications,
            avg_cost=avg_cost,
            macro_f1=macro_f1,
            n_violations=n_violations,
            violated_classes=violated_classes,
        )

    def _route_single(
        self,
        x: np.ndarray,
        exit_classes: dict[int, set[int]],
        passthrough_probs: dict[int, dict[int, float]],
        role_model_quality: np.ndarray,
        class_dist: np.ndarray,
        safety_checker: ChainSafetyChecker,
    ) -> tuple[int, float, list[tuple[int, int]], bool]:
        """Route one input through the greedy cascade.

        Returns (prediction, total_cost, trajectory, fell_through).
        trajectory is list of (model_idx, predicted_class) for each model queried.
        """
        current_belief = class_dist.copy()
        available = list(range(len(self.models)))
        available.remove(self.role_model_idx)
        chain: list[int] = []
        trajectory: list[tuple[int, int]] = []
        total_cost = 0.0

        while available:
            sel_idx = ModelSelector.select_next_model(
                available, exit_classes, current_belief, self.costs
            )
            if sel_idx is None:
                break

            available.remove(sel_idx)

            if not safety_checker.check_chain_safety(
                chain, sel_idx, exit_classes, passthrough_probs,
                role_model_quality, class_dist, self.epsilon,
            ):
                continue

            # Execute model
            x_input = x.reshape(1, -1) if x.ndim == 1 else x
            preds, probs = self.models[sel_idx].predict(x_input)
            pred = int(preds[0])
            prob_vec = probs[0]

            chain.append(sel_idx)
            trajectory.append((sel_idx, pred))
            total_cost += self.costs[sel_idx]

            # Exit or continue
            if pred in exit_classes[sel_idx]:
                return pred, total_cost, trajectory, False

            current_belief = ModelSelector.update_beliefs(
                current_belief, prob_vec, exit_classes[sel_idx]
            )

        # Fallback to role model
        x_input = x.reshape(1, -1) if x.ndim == 1 else x
        preds, probs = self.models[self.role_model_idx].predict(x_input)
        pred = int(preds[0])
        total_cost += self.costs[self.role_model_idx]
        chain.append(self.role_model_idx)
        trajectory.append((self.role_model_idx, pred))

        return pred, total_cost, trajectory, True

    def _sample_cms(self) -> dict[int, np.ndarray]:
        """Sample confusion matrices from Dirichlet posteriors."""
        sampled = {}
        for model_idx, phi in self.phi.items():
            cm = np.zeros((self.n_classes, self.n_classes))
            for j in range(self.n_classes):
                cm[j, :] = np.random.dirichlet(phi[j, :])
            sampled[model_idx] = cm
        return sampled

    def _get_oracle_label(self, x: np.ndarray, y_true: int | None = None) -> int:
        """Get oracle label for a single input."""
        if self.oracle_mode == "ground_truth":
            if y_true is None:
                raise ValueError("oracle_mode='ground_truth' requires y to be provided")
            return int(y_true)

        # oracle_mode == 'role_model'
        x_input = x.reshape(1, -1) if x.ndim == 1 else x
        preds, _ = self.models[self.role_model_idx].predict(x_input)
        return int(preds[0])

    def _should_verify(self, exit_model_idx: int, pred_class: int) -> bool:
        """Decide whether to verify an exited input.

        Based on uncertainty (1/sqrt(N_total)) and proximity of posterior mean
        accuracy to the epsilon threshold.
        """
        phi_row = self.phi[exit_model_idx][pred_class]
        n_total = phi_row.sum()
        uncertainty = 1.0 / np.sqrt(n_total)

        # Posterior mean accuracy for this (true=pred_class, pred=pred_class)
        acc_mean = phi_row[pred_class] / n_total

        # Role model posterior mean accuracy for this class
        rm_phi_row = self.phi[self.role_model_idx][pred_class]
        rm_acc = rm_phi_row[pred_class] / rm_phi_row.sum()

        # How close is accuracy to the epsilon threshold
        threshold = (1 - self.epsilon) * rm_acc
        gap = abs(acc_mean - threshold)
        proximity = 1.0 / (gap + 0.01)

        beta = 0.1
        p_verify = min(1.0, beta * (uncertainty + 0.5 * proximity))
        return np.random.random() < p_verify

    def _update_posterior(self, model_idx: int, true_class: int, pred_class: int):
        """Increment Dirichlet count: phi[model_idx][true_class][pred_class] += 1."""
        self.phi[model_idx][true_class, pred_class] += 1

    def lazy_bootstrap(
        self,
        X_bootstrap: np.ndarray,
        y_bootstrap: np.ndarray | None = None,
    ):
        """Phase 1: Run oracle + cheapest model on first N_0 inputs.

        Builds initial posterior for the cheapest model only, avoiding the
        cost of running the full portfolio.
        """
        # Find cheapest non-role model
        cheapest_idx = None
        cheapest_cost = float("inf")
        for i in range(len(self.models)):
            if i == self.role_model_idx:
                continue
            if self.costs[i] < cheapest_cost:
                cheapest_cost = self.costs[i]
                cheapest_idx = i

        if cheapest_idx is None:
            return

        for idx in range(len(X_bootstrap)):
            x = X_bootstrap[idx]
            y_true = y_bootstrap[idx] if y_bootstrap is not None else None

            # Run cheapest model
            x_input = x.reshape(1, -1) if x.ndim == 1 else x
            preds, _ = self.models[cheapest_idx].predict(x_input)
            pred_class = int(preds[0])

            # Get oracle label
            oracle_label = self._get_oracle_label(x, y_true)

            # Update posterior for cheapest model only
            self._update_posterior(cheapest_idx, oracle_label, pred_class)
