"""Tests for weight policies and scorers."""

import numpy as np
import pytest

from qiskit_addon_hgle.policies import (
    CSSWeightPolicy,
    FixedWeightPolicy,
    PolicyInput,
    PolicyOutput,
)
from qiskit_addon_hgle.scorers import (
    BDSScorer,
    CQSScorer,
    EESScorer,
    LSSScorer,
    VRSScorer,
)


class TestPolicyInput:
    """Tests for PolicyInput data structure."""

    def test_basic_creation(self):
        """Test basic PolicyInput creation."""
        inp = PolicyInput(
            energies={"svd": -5.0, "parity": -4.9, "direct": -5.1},
            kappas={"svd": 0.1, "parity": 0.0, "direct": 0.0},
            iteration=50,
            total_budget=100,
            best_energy=-6.0,
        )

        assert inp.energies["svd"] == -5.0
        assert inp.kappas["svd"] == 0.1
        assert inp.iteration == 50
        assert inp.total_budget == 100
        assert inp.best_energy == -6.0

    def test_progress_property(self):
        """Test progress calculation."""
        inp = PolicyInput(
            energies={"svd": -5.0},
            kappas={"svd": 0.1},
            iteration=25,
            total_budget=100,
            best_energy=-6.0,
        )
        assert inp.progress == 0.25

        # Edge case: zero budget
        inp_zero = PolicyInput(
            energies={"svd": -5.0},
            kappas={"svd": 0.1},
            iteration=50,
            total_budget=0,
            best_energy=-6.0,
        )
        assert inp_zero.progress == 0.5

    def test_strategy_names(self):
        """Test strategy names are sorted."""
        inp = PolicyInput(
            energies={"direct": -5.0, "svd": -4.9, "parity": -5.1},
            kappas={"direct": 0.0, "svd": 0.1, "parity": 0.0},
            iteration=0,
            total_budget=100,
            best_energy=-6.0,
        )
        assert inp.strategy_names == ["direct", "parity", "svd"]


class TestPolicyOutput:
    """Tests for PolicyOutput data structure."""

    def test_weights_tuple(self):
        """Test weights_tuple conversion."""
        output = PolicyOutput(
            weights={"svd": 0.5, "parity": 0.3, "direct": 0.2},
            diagnostics={"ees": 0.5},
        )

        # Default order
        assert output.weights_tuple() == (0.5, 0.3, 0.2)

        # Custom order
        assert output.weights_tuple(["direct", "parity", "svd"]) == (0.2, 0.3, 0.5)


class TestCQSScorer:
    """Tests for CQS scorer."""

    def test_basic_computation(self):
        """Test CQS = 1 - kappa."""
        scorer = CQSScorer()
        inp = PolicyInput(
            energies={"svd": -5.0, "parity": -4.9, "direct": -5.1},
            kappas={"svd": 0.1, "parity": 0.0, "direct": 0.0},
            iteration=0,
            total_budget=100,
            best_energy=-6.0,
        )

        scores = scorer.compute(inp)

        assert scores["cqs_svd"] == pytest.approx(0.9)
        assert scores["cqs_parity"] == pytest.approx(1.0)
        assert scores["cqs_direct"] == pytest.approx(1.0)

    def test_reset_is_noop(self):
        """Test reset doesn't break stateless scorer."""
        scorer = CQSScorer()
        scorer.reset()  # Should not raise


class TestVRSScorer:
    """Tests for VRS scorer."""

    def test_default_during_warmup(self):
        """Test default values returned during warmup."""
        scorer = VRSScorer(warmup=15)

        inp = PolicyInput(
            energies={"svd": -5.0, "parity": -4.9, "direct": -5.1},
            kappas={"svd": 0.1, "parity": 0.0, "direct": 0.0},
            iteration=5,
            total_budget=100,
            best_energy=-6.0,
        )

        scores = scorer.compute(inp)

        # Should return defaults during warmup
        assert scores["vrs_svd"] == 2.0
        assert scores["vrs_parity"] == 1.1
        assert scores["vrs_direct"] == 1.0

    def test_variance_estimation_after_warmup(self):
        """Test variance estimation kicks in after warmup."""
        scorer = VRSScorer(warmup=5, window_size=5)

        # Simulate iterations with varying energies
        for i in range(10):
            inp = PolicyInput(
                energies={
                    "svd": -5.0 + np.random.randn() * 0.1,
                    "parity": -5.0 + np.random.randn() * 0.2,
                    "direct": -5.0 + np.random.randn() * 0.3,
                },
                kappas={"svd": 0.1, "parity": 0.0, "direct": 0.0},
                iteration=i,
                total_budget=100,
                best_energy=-6.0,
            )
            scores = scorer.compute(inp)

        # After warmup, VRS should reflect actual variance ratios
        # SVD should have lower variance, so higher VRS
        assert "vrs_svd" in scores
        assert "vrs_direct" in scores
        assert scores["vrs_direct"] == 1.0

    def test_reset_clears_history(self):
        """Test reset clears accumulated history."""
        scorer = VRSScorer(warmup=5)

        # Accumulate some history
        for i in range(10):
            inp = PolicyInput(
                energies={"svd": -5.0, "direct": -5.0},
                kappas={"svd": 0.1, "direct": 0.0},
                iteration=i,
                total_budget=100,
                best_energy=-6.0,
            )
            scorer.compute(inp)

        scorer.reset()

        # After reset, should return defaults again
        inp = PolicyInput(
            energies={"svd": -5.0, "direct": -5.0},
            kappas={"svd": 0.1, "direct": 0.0},
            iteration=0,
            total_budget=100,
            best_energy=-6.0,
        )
        scores = scorer.compute(inp)
        assert scores["vrs_svd"] == 2.0  # Default


class TestBDSScorer:
    """Tests for BDS scorer."""

    def test_default_during_warmup(self):
        """Test returns 1.0 during warmup (no bias detected)."""
        scorer = BDSScorer(warmup=5)

        inp = PolicyInput(
            energies={"svd": -3.0, "parity": -4.8, "direct": -5.0},
            kappas={"svd": 0.1, "parity": 0.0, "direct": 0.0},
            iteration=2,
            total_budget=100,
            best_energy=-6.0,
        )

        scores = scorer.compute(inp)

        assert scores["bds_svd"] == 1.0
        assert scores["bds_parity"] == 1.0
        assert scores["bds_direct"] == 1.0

    def test_detects_systematic_bias(self):
        """Test BDS detects systematic bias after warmup."""
        scorer = BDSScorer(warmup=5, threshold=0.2, window_size=5)

        # SVD consistently deviates from direct
        for i in range(10):
            inp = PolicyInput(
                energies={
                    "svd": -3.0,  # 40% off from direct
                    "parity": -4.9,  # 2% off from direct
                    "direct": -5.0,
                },
                kappas={"svd": 0.1, "parity": 0.0, "direct": 0.0},
                iteration=i,
                total_budget=100,
                best_energy=-6.0,
            )
            scores = scorer.compute(inp)

        # SVD should have low BDS (high bias)
        assert scores["bds_svd"] < 0.5
        # Parity should have high BDS (low bias)
        assert scores["bds_parity"] > 0.8
        # Direct always 1.0
        assert scores["bds_direct"] == 1.0


class TestEESScorer:
    """Tests for EES scorer."""

    def test_high_ees_early(self):
        """Test EES is high during early optimization (exploration)."""
        scorer = EESScorer(steepness=5.0)

        inp = PolicyInput(
            energies={"svd": -5.0},
            kappas={"svd": 0.1},
            iteration=0,
            total_budget=100,
            best_energy=-6.0,
        )

        scores = scorer.compute(inp)
        assert scores["ees"] > 0.9

    def test_low_ees_late(self):
        """Test EES is low during late optimization (exploitation)."""
        scorer = EESScorer(steepness=5.0)

        inp = PolicyInput(
            energies={"svd": -5.0},
            kappas={"svd": 0.1},
            iteration=100,
            total_budget=100,
            best_energy=-6.0,
        )

        scores = scorer.compute(inp)
        assert scores["ees"] < 0.1

    def test_mid_ees_at_midpoint(self):
        """Test EES is ~0.5 at midpoint."""
        scorer = EESScorer(steepness=5.0)

        inp = PolicyInput(
            energies={"svd": -5.0},
            kappas={"svd": 0.1},
            iteration=50,
            total_budget=100,
            best_energy=-6.0,
        )

        scores = scorer.compute(inp)
        assert 0.4 < scores["ees"] < 0.6


class TestLSSScorer:
    """Tests for LSS scorer."""

    def test_default_with_insufficient_history(self):
        """Test returns default LSS with insufficient history."""
        scorer = LSSScorer(window_size=10, default_lss=1.0)

        inp = PolicyInput(
            energies={"direct": -5.0},
            kappas={"direct": 0.0},
            iteration=0,
            total_budget=100,
            best_energy=-6.0,
        )

        scores = scorer.compute(inp)
        assert scores["lss"] == 1.0

    def test_estimates_smoothness(self):
        """Test LSS estimation from energy history."""
        scorer = LSSScorer(window_size=10)

        # Simulate smooth descent
        for i in range(15):
            inp = PolicyInput(
                energies={"direct": -5.0 - i * 0.1},  # Smooth linear descent
                kappas={"direct": 0.0},
                iteration=i,
                total_budget=100,
                best_energy=-6.0,
                extra={"affine_energy": -5.0 - i * 0.1},
            )
            scores = scorer.compute(inp)

        # Smooth landscape should have high LSS
        assert scores["lss"] > 1.0


class TestFixedWeightPolicy:
    """Tests for FixedWeightPolicy."""

    def test_returns_fixed_weights(self):
        """Test policy returns same weights regardless of input."""
        policy = FixedWeightPolicy({"svd": 0.5, "parity": 0.3, "direct": 0.2})

        inp1 = PolicyInput(
            energies={"svd": -5.0, "parity": -4.9, "direct": -5.1},
            kappas={"svd": 0.1, "parity": 0.0, "direct": 0.0},
            iteration=0,
            total_budget=100,
            best_energy=-6.0,
        )

        inp2 = PolicyInput(
            energies={"svd": -10.0, "parity": -9.0, "direct": -8.0},
            kappas={"svd": 0.5, "parity": 0.3, "direct": 0.0},
            iteration=99,
            total_budget=100,
            best_energy=-12.0,
        )

        out1 = policy.update(inp1)
        out2 = policy.update(inp2)

        assert out1.weights == out2.weights
        assert out1.weights == {"svd": 0.5, "parity": 0.3, "direct": 0.2}

    def test_uniform_factory(self):
        """Test uniform weight factory."""
        policy = FixedWeightPolicy.uniform(["a", "b", "c"])
        inp = PolicyInput(
            energies={"a": 0, "b": 0, "c": 0},
            kappas={"a": 0, "b": 0, "c": 0},
            iteration=0,
            total_budget=100,
            best_energy=0,
        )

        out = policy.update(inp)
        for w in out.weights.values():
            assert w == pytest.approx(1 / 3)

    def test_single_strategy_factories(self):
        """Test single-strategy factories."""
        svd_only = FixedWeightPolicy.svd_only()
        direct_only = FixedWeightPolicy.direct_only()

        assert svd_only.weights["svd"] == 1.0
        assert svd_only.weights["direct"] == 0.0

        assert direct_only.weights["direct"] == 1.0
        assert direct_only.weights["svd"] == 0.0


class TestCSSWeightPolicy:
    """Tests for CSSWeightPolicy."""

    def test_basic_update(self):
        """Test basic weight computation."""
        policy = CSSWeightPolicy(tau_css=1.0)

        inp = PolicyInput(
            energies={"svd": -5.0, "parity": -4.9, "direct": -5.1},
            kappas={"svd": 0.1, "parity": 0.0, "direct": 0.0},
            iteration=50,
            total_budget=100,
            best_energy=-6.0,
        )

        output = policy.update(inp)

        # Weights should sum to 1
        assert sum(output.weights.values()) == pytest.approx(1.0)

        # All weights should be within bounds
        for w in output.weights.values():
            assert 0.05 <= w <= 0.8

        # Diagnostics should include computed scores
        assert "cqs_svd" in output.diagnostics
        assert "vrs_svd" in output.diagnostics
        assert "ees" in output.diagnostics
        assert "css_svd" in output.diagnostics

    def test_exploration_phase_favors_svd(self):
        """Test that early iterations favor SVD (variance reduction)."""
        policy = CSSWeightPolicy(tau_css=1.0)

        # Early iteration
        inp = PolicyInput(
            energies={"svd": -5.0, "parity": -4.9, "direct": -5.1},
            kappas={"svd": 0.1, "parity": 0.0, "direct": 0.0},
            iteration=0,
            total_budget=100,
            best_energy=-6.0,
        )

        output = policy.update(inp)

        # During exploration, SVD should have reasonable weight
        # (exact values depend on VRS defaults)
        assert output.weights["svd"] > 0.2

    def test_exploitation_phase_favors_direct(self):
        """Test that late iterations favor direct (fidelity)."""
        policy = CSSWeightPolicy(tau_css=1.0)

        # Run through many iterations to accumulate state
        for i in range(60):
            inp = PolicyInput(
                energies={"svd": -5.0, "parity": -4.9, "direct": -5.1},
                kappas={"svd": 0.1, "parity": 0.0, "direct": 0.0},
                iteration=i,
                total_budget=60,
                best_energy=-6.0,
            )
            output = policy.update(inp)

        # During exploitation, direct should have higher weight
        # (SVD's CQS term is penalized when EES is low)
        assert output.weights["direct"] > output.weights["svd"]

    def test_reset_clears_state(self):
        """Test reset clears internal scorer states."""
        policy = CSSWeightPolicy()

        # Accumulate some history
        for i in range(20):
            inp = PolicyInput(
                energies={"svd": -5.0, "parity": -4.9, "direct": -5.1},
                kappas={"svd": 0.1, "parity": 0.0, "direct": 0.0},
                iteration=i,
                total_budget=100,
                best_energy=-6.0,
            )
            policy.update(inp)

        policy.reset()

        # After reset, should behave like fresh policy
        inp = PolicyInput(
            energies={"svd": -5.0, "parity": -4.9, "direct": -5.1},
            kappas={"svd": 0.1, "parity": 0.0, "direct": 0.0},
            iteration=0,
            total_budget=100,
            best_energy=-6.0,
        )
        output = policy.update(inp)

        # Should use default VRS values (warmup not complete)
        assert output.diagnostics["vrs_svd"] == 2.0

    def test_from_legacy_params(self):
        """Test factory method for backward compatibility."""
        policy = CSSWeightPolicy.from_legacy_params(
            tau_css=2.0,
            lambda_lss=0.5,
            weight_bounds=(0.1, 0.7),
            enable_bias_detection=True,
        )

        assert policy.tau_css == 2.0
        assert policy.lambda_lss == 0.5
        assert policy.weight_bounds == (0.1, 0.7)
        assert policy.enable_bds is True

    def test_with_bds_enabled(self):
        """Test policy with BDS scorer enabled."""
        policy = CSSWeightPolicy(enable_bds=True)

        inp = PolicyInput(
            energies={"svd": -5.0, "parity": -4.9, "direct": -5.1},
            kappas={"svd": 0.1, "parity": 0.0, "direct": 0.0},
            iteration=0,
            total_budget=100,
            best_energy=-6.0,
        )

        output = policy.update(inp)

        # BDS scores should be in diagnostics
        assert "bds_svd" in output.diagnostics
        assert "bds_parity" in output.diagnostics
        assert "bds_direct" in output.diagnostics
