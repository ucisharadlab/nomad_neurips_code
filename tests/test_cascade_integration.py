"""Integration tests for NomadCascade end-to-end."""

import numpy as np
import pytest
from nomad.cascade import NomadCascade, CascadeResult


class TestNomadCascadeEndToEnd:
    def test_fit_and_predict(self, synthetic_data_3class, trained_sklearn_models):
        d = synthetic_data_3class
        models = trained_sklearn_models

        cascade = NomadCascade(
            models=models, role_model_idx=2, epsilon=0.10,
        )
        cascade.fit(d["X_val"], d["y_val"])

        preds, costs, results = cascade.predict(d["X_test"])
        assert preds.shape == (len(d["X_test"]),)
        assert costs.shape == (len(d["X_test"]),)
        assert len(results) == len(d["X_test"])
        assert all(isinstance(r, CascadeResult) for r in results)

    def test_predictions_are_valid_classes(self, synthetic_data_3class, trained_sklearn_models):
        d = synthetic_data_3class
        cascade = NomadCascade(
            models=trained_sklearn_models, role_model_idx=2, epsilon=0.10,
        )
        cascade.fit(d["X_val"], d["y_val"])
        preds, _, _ = cascade.predict(d["X_test"])
        assert all(0 <= p < d["n_classes"] for p in preds)

    def test_costs_are_positive(self, synthetic_data_3class, trained_sklearn_models):
        d = synthetic_data_3class
        cascade = NomadCascade(
            models=trained_sklearn_models, role_model_idx=2, epsilon=0.10,
        )
        cascade.fit(d["X_val"], d["y_val"])
        _, costs, _ = cascade.predict(d["X_test"])
        assert all(c > 0 for c in costs)

    def test_cascade_result_chain_nonempty(self, synthetic_data_3class, trained_sklearn_models):
        d = synthetic_data_3class
        cascade = NomadCascade(
            models=trained_sklearn_models, role_model_idx=2, epsilon=0.10,
        )
        cascade.fit(d["X_val"], d["y_val"])
        _, _, results = cascade.predict(d["X_test"])
        for r in results:
            assert len(r.chain) >= 1

    def test_fallback_uses_role_model(self, synthetic_data_3class, trained_sklearn_models):
        """When cascade falls back, the role model should be in the chain."""
        d = synthetic_data_3class
        cascade = NomadCascade(
            models=trained_sklearn_models, role_model_idx=2, epsilon=0.10,
        )
        cascade.fit(d["X_val"], d["y_val"])
        _, _, results = cascade.predict(d["X_test"])
        for r in results:
            if r.used_fallback:
                assert 2 in r.chain  # role model idx

    def test_fit_populates_attributes(self, synthetic_data_3class, trained_sklearn_models):
        d = synthetic_data_3class
        cascade = NomadCascade(
            models=trained_sklearn_models, role_model_idx=2, epsilon=0.10,
        )
        cascade.fit(d["X_val"], d["y_val"])

        assert cascade.n_classes == 3
        assert len(cascade.confusion_matrices) == 3
        assert len(cascade.exit_classes) == 3
        assert len(cascade.costs) == 3
        assert cascade.analyzer is not None
        assert cascade.safety_checker is not None
        assert cascade.role_model_quality.shape == (3,)

    def test_higher_epsilon_cheaper(self, synthetic_data_3class, trained_sklearn_models):
        """Higher epsilon tolerance should generally produce cheaper cascades."""
        d = synthetic_data_3class
        models = trained_sklearn_models

        cascade_tight = NomadCascade(models=models, role_model_idx=2, epsilon=0.01)
        cascade_tight.fit(d["X_val"], d["y_val"])
        _, costs_tight, _ = cascade_tight.predict(d["X_test"])

        cascade_loose = NomadCascade(models=models, role_model_idx=2, epsilon=0.30)
        cascade_loose.fit(d["X_val"], d["y_val"])
        _, costs_loose, _ = cascade_loose.predict(d["X_test"])

        # Loose epsilon allows more early exits -> lower or equal average cost
        assert costs_loose.mean() <= costs_tight.mean() + 1e-6

    def test_predict_single(self, synthetic_data_3class, trained_sklearn_models):
        d = synthetic_data_3class
        cascade = NomadCascade(
            models=trained_sklearn_models, role_model_idx=2, epsilon=0.10,
        )
        cascade.fit(d["X_val"], d["y_val"])

        result = cascade.predict_single(d["X_test"][0])
        assert isinstance(result, CascadeResult)
        assert 0 <= result.prediction < 3
        assert result.total_cost > 0
        assert len(result.chain) >= 1

    def test_per_class_safety_stricter(self, synthetic_data_3class, trained_sklearn_models):
        """Per-class safety should produce equal or higher cost than global."""
        d = synthetic_data_3class
        models = trained_sklearn_models

        cascade_global = NomadCascade(
            models=models, role_model_idx=2, epsilon=0.10, safety_scope="global",
        )
        cascade_global.fit(d["X_val"], d["y_val"])
        _, costs_global, _ = cascade_global.predict(d["X_test"])

        cascade_per_class = NomadCascade(
            models=models, role_model_idx=2, epsilon=0.10, safety_scope="per_class",
        )
        cascade_per_class.fit(d["X_val"], d["y_val"])
        _, costs_per_class, _ = cascade_per_class.predict(d["X_test"])

        # Per-class is stricter, so costs should be >= global
        # Allow small tolerance for numerical edge cases
        assert costs_per_class.mean() >= costs_global.mean() - 1e-6


class TestNomadCascadeBamdpIntegration:
    def test_bamdp_runs_end_to_end(self, synthetic_data_3class, trained_sklearn_models):
        """BAMDP should process a stream and return epoch results."""
        from nomad.bamdp import BayesAdaptiveCascade, EpochResult

        d = synthetic_data_3class
        models = trained_sklearn_models

        bamdp = BayesAdaptiveCascade(
            models=models, role_model_idx=2, epsilon=0.10,
            n_classes=3, alpha_0=1.0, epoch_size=25,
            oracle_mode="ground_truth",
        )

        results = bamdp.process_stream(d["X_test"], d["y_test"])
        assert len(results) >= 1
        for r in results:
            assert isinstance(r, EpochResult)
            assert r.n_events > 0
            assert r.avg_cost > 0
            assert r.macro_f1 is not None

    def test_bamdp_lazy_bootstrap(self, synthetic_data_3class, trained_sklearn_models):
        from nomad.bamdp import BayesAdaptiveCascade

        d = synthetic_data_3class
        models = trained_sklearn_models

        bamdp = BayesAdaptiveCascade(
            models=models, role_model_idx=2, epsilon=0.10,
            n_classes=3, alpha_0=1.0, epoch_size=25,
            oracle_mode="ground_truth",
        )

        # Bootstrap should update posterior of cheapest model
        initial_phi_sum = bamdp.phi[0].sum()
        bamdp.lazy_bootstrap(d["X_val"][:20], d["y_val"][:20])
        updated_phi_sum = bamdp.phi[0].sum()
        assert updated_phi_sum > initial_phi_sum

    def test_bamdp_callback(self, synthetic_data_3class, trained_sklearn_models):
        from nomad.bamdp import BayesAdaptiveCascade

        d = synthetic_data_3class
        models = trained_sklearn_models
        callback_log = []

        bamdp = BayesAdaptiveCascade(
            models=models, role_model_idx=2, epsilon=0.10,
            n_classes=3, epoch_size=25,
            oracle_mode="ground_truth",
        )

        bamdp.process_stream(
            d["X_test"], d["y_test"],
            callback=lambda idx, r: callback_log.append(idx),
        )
        assert len(callback_log) >= 1

    def test_bamdp_posterior_updates(self, synthetic_data_3class, trained_sklearn_models):
        from nomad.bamdp import BayesAdaptiveCascade

        d = synthetic_data_3class
        models = trained_sklearn_models

        bamdp = BayesAdaptiveCascade(
            models=models, role_model_idx=2, epsilon=0.10,
            n_classes=3, alpha_0=1.0, epoch_size=50,
            oracle_mode="ground_truth",
        )

        initial_total = sum(phi.sum() for phi in bamdp.phi.values())
        bamdp.process_stream(d["X_test"], d["y_test"])
        final_total = sum(phi.sum() for phi in bamdp.phi.values())

        # Posteriors should have been updated (Dirichlet counts increase)
        assert final_total > initial_total
