"""Utility-based model selection and Bayesian belief updates."""

import numpy as np


class ModelSelector:
    """Selects models greedily by utility and updates beliefs after each step."""

    @staticmethod
    def compute_utility(
        exit_classes: set[int], current_belief: np.ndarray, cost: float
    ) -> float:
        """U(M_i) = P(resolution) / cost = sum(belief[j] for j in exit_classes) / cost."""
        if cost <= 0:
            return float("inf")
        resolution_prob = sum(current_belief[j] for j in exit_classes)
        return resolution_prob / cost

    @staticmethod
    def select_next_model(
        available_indices: list[int],
        exit_classes_dict: dict[int, set[int]],
        current_belief: np.ndarray,
        costs: list[float],
    ) -> int | None:
        """Select model with highest utility among available models.

        Returns model index or None if no models available.
        """
        if not available_indices:
            return None

        best_idx = None
        best_utility = -1.0

        for idx in available_indices:
            ec = exit_classes_dict.get(idx, set())
            u = ModelSelector.compute_utility(ec, current_belief, costs[idx])
            if u > best_utility:
                best_utility = u
                best_idx = idx

        return best_idx

    @staticmethod
    def update_beliefs(
        current_belief: np.ndarray,
        softmax_output: np.ndarray,
        exit_classes: set[int],
    ) -> np.ndarray:
        """Bayesian belief update after a non-exit prediction.

        1. Zero out exit classes (input is unlikely to belong to them)
        2. Hadamard product with softmax output
        3. Renormalize
        """
        new_belief = current_belief.copy()

        # Zero out exit classes
        for j in exit_classes:
            new_belief[j] = 0.0

        # Hadamard product with softmax
        new_belief = new_belief * softmax_output

        # Renormalize
        total = new_belief.sum()
        if total > 0:
            new_belief /= total
        else:
            # Fallback: uniform over non-exit classes
            non_exit = [j for j in range(len(new_belief)) if j not in exit_classes]
            if non_exit:
                new_belief[non_exit] = 1.0 / len(non_exit)

        return new_belief
