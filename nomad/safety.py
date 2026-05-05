"""Chain safety checks: per-class, global, conservative, relaxed, PAC."""

import numpy as np
from typing import Literal


class ChainSafetyChecker:
    """Verifies that a candidate chain maintains epsilon-comparability."""

    # Minimum validation samples per class for PAC certification.
    # Classes below this are routed to the role model by default
    # and excluded from the safety check (not enough data to certify).
    MIN_CERTIFIABLE_SAMPLES = 30

    def __init__(
        self,
        scope: Literal["per_class", "global"] = "global",
        estimation: Literal["conservative", "relaxed"] = "relaxed",
        pac_delta: float | None = None,
        n_models: int | None = None,
        n_classes: int | None = None,
        n_val_per_class: np.ndarray | None = None,
        model_f1s: dict[int, np.ndarray] | None = None,
    ):
        self.scope = scope
        self.estimation = estimation
        self.pac_delta = pac_delta
        self.n_models = n_models
        self.n_classes = n_classes
        self.n_val_per_class = n_val_per_class
        self.model_f1s = model_f1s or {}

        # Identify certifiable classes (enough validation samples for PAC bounds)
        self.certifiable_classes: set[int] = set()
        if n_val_per_class is not None:
            for j in range(len(n_val_per_class)):
                if n_val_per_class[j] >= self.MIN_CERTIFIABLE_SAMPLES:
                    self.certifiable_classes.add(j)
        elif n_classes is not None:
            self.certifiable_classes = set(range(n_classes))

    def _get_passthrough(
        self, model_idx: int, class_idx: int, passthrough_dict: dict
    ) -> float:
        """Get passthrough probability, applying LCB correction for PAC mode."""
        pt = passthrough_dict.get(model_idx, {}).get(class_idx, 1.0)

        if self.pac_delta is not None and self.n_val_per_class is not None:
            n_j = self.n_val_per_class[class_idx]
            if n_j > 0:
                gamma = np.sqrt(
                    np.log(2 * self.n_models * self.n_classes / self.pac_delta)
                    / (2 * n_j)
                )
                pt = max(0.0, pt - gamma)

        return pt

    def check_chain_safety(
        self,
        chain: list[int],
        candidate_idx: int,
        exit_classes_dict: dict[int, set[int]],
        passthrough_dict: dict[int, dict[int, float]],
        role_model_quality: np.ndarray,
        class_dist: np.ndarray,
        epsilon: float,
    ) -> bool:
        """Check if appending candidate_idx to chain preserves quality guarantees.

        Args:
            chain: Current chain (list of model indices already in cascade)
            candidate_idx: Model to potentially append
            exit_classes_dict: model_idx -> set of exit class indices
            passthrough_dict: model_idx -> {class_idx -> passthrough_prob}
            role_model_quality: Per-class F1 of role model
            class_dist: P(C_j) for each class
            epsilon: Quality tolerance
        """
        proposed_chain = chain + [candidate_idx]
        n_classes = len(role_model_quality)

        # Find exit model for each class in the proposed chain
        exit_model = {}
        for j in range(n_classes):
            for m_idx in proposed_chain:
                if j in exit_classes_dict.get(m_idx, set()):
                    exit_model[j] = m_idx
                    break
            # If no exit model found, role model handles it (not in chain)

        # Compute projected quality for each class
        proj_quality = np.zeros(n_classes)
        for j in range(n_classes):
            if j not in exit_model:
                # Class handled by role model fallback
                proj_quality[j] = role_model_quality[j]
                # But must survive all models in chain without premature capture
                survival = 1.0
                for m_idx in proposed_chain:
                    if j not in exit_classes_dict.get(m_idx, set()):
                        survival *= self._get_passthrough(m_idx, j, passthrough_dict)
                proj_quality[j] = survival * role_model_quality[j]
            else:
                # Class exits at exit_model[j]
                em = exit_model[j]

                # Use actual model F1 if available, otherwise fall back to bound
                if em in self.model_f1s:
                    em_quality_j = self.model_f1s[em][j]
                else:
                    em_quality_j = role_model_quality[j] * (1 - epsilon)

                # Survival through all models before exit model
                survival = 1.0
                for m_idx in proposed_chain:
                    if m_idx == em:
                        break
                    if j not in exit_classes_dict.get(m_idx, set()):
                        survival *= self._get_passthrough(m_idx, j, passthrough_dict)

                proj_quality[j] = survival * em_quality_j

        # Check safety condition
        threshold = (1 - epsilon) * role_model_quality

        if self.scope == "per_class":
            return all(
                proj_quality[j] >= threshold[j]
                for j in range(n_classes)
                if role_model_quality[j] > 0 and j in self.certifiable_classes
            )
        else:  # global
            # Only weight certifiable classes in global check
            mask = np.array([j in self.certifiable_classes for j in range(n_classes)])
            if not mask.any():
                return True
            w = class_dist * mask
            w_sum = w.sum()
            if w_sum == 0:
                return True
            weighted_proj = (w * proj_quality).sum() / w_sum
            weighted_threshold = (w * threshold).sum() / w_sum
            return weighted_proj >= weighted_threshold
