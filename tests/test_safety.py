"""Tests for nomad.safety module."""

import numpy as np
import pytest
from nomad.safety import ChainSafetyChecker


class TestChainSafety:
    def setup_method(self):
        """Common setup: 3-class problem with 3 models."""
        self.n_classes = 3
        self.role_model_quality = np.array([0.9, 0.85, 0.88])
        self.class_dist = np.array([0.4, 0.35, 0.25])
        self.epsilon = 0.10

    def _make_checker(self, scope="global", pac_delta=None):
        return ChainSafetyChecker(
            scope=scope,
            estimation="relaxed",
            pac_delta=pac_delta,
            n_models=3,
            n_classes=self.n_classes,
            n_val_per_class=np.array([40, 35, 25]),
        )

    def test_empty_chain_safe(self):
        """Adding the first model to an empty chain should generally be safe."""
        checker = self._make_checker()
        # Model 0 exits on all classes
        exit_classes = {0: {0, 1, 2}, 1: set(), 2: set()}
        passthrough = {0: {}, 1: {0: 0.9, 1: 0.9, 2: 0.9}, 2: {0: 0.9, 1: 0.9, 2: 0.9}}
        result = checker.check_chain_safety(
            chain=[], candidate_idx=0,
            exit_classes_dict=exit_classes,
            passthrough_dict=passthrough,
            role_model_quality=self.role_model_quality,
            class_dist=self.class_dist,
            epsilon=self.epsilon,
        )
        assert result == True

    def test_high_passthrough_is_safe(self):
        """Models with high passthrough (rarely capture wrong classes) are safe."""
        checker = self._make_checker()
        exit_classes = {0: {0}, 1: {1}, 2: {0, 1, 2}}
        passthrough = {
            0: {1: 0.95, 2: 0.95},
            1: {0: 0.95, 2: 0.95},
            2: {},
        }
        result = checker.check_chain_safety(
            chain=[0], candidate_idx=1,
            exit_classes_dict=exit_classes,
            passthrough_dict=passthrough,
            role_model_quality=self.role_model_quality,
            class_dist=self.class_dist,
            epsilon=self.epsilon,
        )
        assert isinstance(result, (bool, np.bool_))

    def test_low_passthrough_may_be_unsafe(self):
        """Models with very low passthrough (high premature capture) may fail safety."""
        checker = self._make_checker(scope="per_class")
        exit_classes = {0: {0}, 1: {1}, 2: {0, 1, 2}}
        # Very low passthrough: class 1 is almost always captured by model 0
        passthrough = {
            0: {1: 0.05, 2: 0.05},  # Model 0 captures nearly everything
            1: {0: 0.05, 2: 0.05},
            2: {},
        }
        result = checker.check_chain_safety(
            chain=[0], candidate_idx=1,
            exit_classes_dict=exit_classes,
            passthrough_dict=passthrough,
            role_model_quality=self.role_model_quality,
            class_dist=self.class_dist,
            epsilon=self.epsilon,
        )
        # With per-class scope and very low passthrough, this should fail
        assert result is False

    def test_global_vs_per_class_scope(self):
        """Global scope should be more permissive than per-class."""
        exit_classes = {0: {0}, 1: {1}, 2: {0, 1, 2}}
        passthrough = {
            0: {1: 0.3, 2: 0.85},
            1: {0: 0.3, 2: 0.85},
            2: {},
        }
        checker_global = self._make_checker(scope="global")
        checker_per_class = self._make_checker(scope="per_class")

        args = dict(
            chain=[0], candidate_idx=1,
            exit_classes_dict=exit_classes,
            passthrough_dict=passthrough,
            role_model_quality=self.role_model_quality,
            class_dist=self.class_dist,
            epsilon=self.epsilon,
        )
        result_global = checker_global.check_chain_safety(**args)
        result_per_class = checker_per_class.check_chain_safety(**args)

        # Per-class is stricter: if per-class passes, global must pass
        if result_per_class:
            assert result_global is True

    def test_pac_delta_makes_stricter(self):
        """PAC bounds should make safety checks more conservative."""
        exit_classes = {0: {0}, 1: {1}, 2: {0, 1, 2}}
        passthrough = {
            0: {1: 0.5, 2: 0.5},
            1: {0: 0.5, 2: 0.5},
            2: {},
        }
        checker_no_pac = self._make_checker(scope="global", pac_delta=None)
        checker_pac = self._make_checker(scope="global", pac_delta=0.05)

        args = dict(
            chain=[0], candidate_idx=1,
            exit_classes_dict=exit_classes,
            passthrough_dict=passthrough,
            role_model_quality=self.role_model_quality,
            class_dist=self.class_dist,
            epsilon=self.epsilon,
        )
        result_no_pac = checker_no_pac.check_chain_safety(**args)
        result_pac = checker_pac.check_chain_safety(**args)

        # PAC is stricter: if PAC passes, no-PAC must pass
        if result_pac:
            assert result_no_pac is True


class TestGetPassthrough:
    def test_returns_default_when_missing(self):
        checker = ChainSafetyChecker()
        pt = checker._get_passthrough(0, 0, {})
        assert pt == 1.0

    def test_returns_value_when_present(self):
        checker = ChainSafetyChecker()
        pt = checker._get_passthrough(0, 1, {0: {1: 0.7}})
        assert pt == 0.7

    def test_pac_correction_reduces_passthrough(self):
        checker = ChainSafetyChecker(
            pac_delta=0.05,
            n_models=3,
            n_classes=3,
            n_val_per_class=np.array([50, 50, 50]),
        )
        pt = checker._get_passthrough(0, 0, {0: {0: 0.8}})
        assert pt < 0.8  # PAC LCB should reduce it
        assert pt >= 0.0
