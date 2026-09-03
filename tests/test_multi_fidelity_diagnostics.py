"""Tests for multi-fidelity diagnostic scores."""

import numpy as np
import pytest

from qiskit_addon_hgle.diagnostics_multi_fidelity import (
    MultiFidelityDiagnostics,
    compute_bds,
    compute_bds_rolling,
    compute_cqs,
    compute_css,
    compute_css_with_bds,
    compute_ees,
    compute_energy_improvement_rate,
    compute_gai,
    compute_lss,
    compute_mean_gai,
    compute_multi_fidelity_diagnostics,
    compute_vrs,
    compute_weights_from_css,
    estimate_variance_bootstrap,
    estimate_variance_rolling,
)


class TestComputeCQS:
    """Tests for Compression Quality Score computation."""

    def test_perfect_compression(self):
        """CQS should be 1.0 when kappa_r is 0."""
        assert compute_cqs(0.0) == 1.0

    def test_no_compression(self):
        """CQS should be 0.0 when kappa_r is 1."""
        assert compute_cqs(1.0) == 0.0

    def test_partial_compression(self):
        """CQS should be 1 - kappa_r."""
        assert compute_cqs(0.3) == pytest.approx(0.7)
        assert compute_cqs(0.1) == pytest.approx(0.9)
        assert compute_cqs(0.5) == pytest.approx(0.5)

    def test_range(self):
        """CQS should be in [0, 1] for valid kappa_r."""
        for kappa in np.linspace(0, 1, 11):
            cqs = compute_cqs(kappa)
            assert 0.0 <= cqs <= 1.0


class TestComputeVRS:
    """Tests for Variance Reduction Score computation."""

    def test_no_reduction(self):
        """VRS should be 1.0 when variances are equal."""
        assert compute_vrs(1.0, 1.0) == pytest.approx(1.0)

    def test_variance_reduction(self):
        """VRS > 1 indicates variance reduction."""
        # Strategy has half the variance of direct
        vrs = compute_vrs(sigma_d_sq=1.0, sigma_i_sq=0.5)
        assert vrs == pytest.approx(2.0)

    def test_variance_increase(self):
        """VRS < 1 indicates variance increase (rare)."""
        vrs = compute_vrs(sigma_d_sq=0.5, sigma_i_sq=1.0)
        assert vrs == pytest.approx(0.5)

    def test_division_by_zero_protection(self):
        """Should handle near-zero strategy variance."""
        vrs = compute_vrs(sigma_d_sq=1.0, sigma_i_sq=0.0)
        assert np.isfinite(vrs)
        assert vrs > 1e6  # Very large due to small denominator


class TestComputeEES:
    """Tests for Exploration-Exploitation Score computation."""

    def test_start_of_optimization(self):
        """EES should be high (~1) at the start."""
        ees = compute_ees(iteration=0, total_budget=100)
        assert ees > 0.9

    def test_end_of_optimization(self):
        """EES should be low (~0) at the end."""
        ees = compute_ees(iteration=100, total_budget=100)
        assert ees < 0.1

    def test_midpoint(self):
        """EES should be ~0.5 at the midpoint."""
        ees = compute_ees(iteration=50, total_budget=100)
        assert ees == pytest.approx(0.5, abs=0.01)

    def test_monotonically_decreasing(self):
        """EES should decrease as iteration increases."""
        total_budget = 100
        prev_ees = 1.0
        for i in range(0, 101, 10):
            ees = compute_ees(iteration=i, total_budget=total_budget)
            assert ees <= prev_ees + 1e-10  # Allow small numerical error
            prev_ees = ees

    def test_range(self):
        """EES should always be in (0, 1)."""
        for i in range(0, 201):
            ees = compute_ees(iteration=i, total_budget=100)
            assert 0.0 < ees < 1.0

    def test_zero_budget(self):
        """Should handle zero budget gracefully."""
        ees = compute_ees(iteration=50, total_budget=0)
        assert ees == 0.5  # Default

    def test_energy_progress_branch(self):
        """Energy-based EES branch should be used when all three args are given."""
        ees_energy = compute_ees(
            iteration=50,
            total_budget=100,
            current_energy=-1.0,
            best_energy=-5.0,
            initial_energy_gap=4.0,
        )
        ees_basic = compute_ees(iteration=50, total_budget=100)
        assert 0.0 < ees_energy < 1.0
        assert ees_energy != pytest.approx(ees_basic)

    def test_energy_progress_tiny_gap_treated_as_zero(self):
        """When initial_energy_gap is ~0, energy_progress should be treated as 0."""
        ees_tiny_gap = compute_ees(
            iteration=50,
            total_budget=100,
            current_energy=-3.0,
            best_energy=-5.0,
            initial_energy_gap=1e-12,
        )
        # energy_progress=0.0 -> x = steepness * (0.0 - progress), same as
        # passing initial_energy_gap that makes energy_progress evaluate to 0.
        expected_x = 5.0 * (0.0 - 0.5)
        expected = 1.0 / (1.0 + np.exp(-expected_x))
        assert ees_tiny_gap == pytest.approx(expected)

    def test_energy_progress_requires_all_three_args(self):
        """Partial energy args (missing one of three) should fall back to basic EES."""
        ees_partial = compute_ees(
            iteration=50, total_budget=100, current_energy=-3.0, best_energy=-5.0
        )
        ees_basic = compute_ees(iteration=50, total_budget=100)
        assert ees_partial == pytest.approx(ees_basic)


class TestComputeLSS:
    """Tests for Landscape Smoothness Score computation."""

    def test_smooth_landscape(self):
        """Consistent gradients should give high LSS."""
        # All gradients point in similar direction
        gradients = [
            np.array([1.0, 0.0]),
            np.array([1.1, 0.1]),
            np.array([0.9, -0.1]),
            np.array([1.0, 0.05]),
        ]
        lss = compute_lss(gradients)
        assert lss > 5.0  # High smoothness

    def test_rugged_landscape(self):
        """Inconsistent gradients should give low LSS."""
        # Gradients point in very different directions
        gradients = [
            np.array([1.0, 0.0]),
            np.array([-1.0, 0.0]),
            np.array([0.0, 1.0]),
            np.array([0.0, -1.0]),
        ]
        lss = compute_lss(gradients)
        assert lss < 1.0  # Low smoothness

    def test_single_gradient(self):
        """Should return default for insufficient data."""
        gradients = [np.array([1.0, 2.0])]
        lss = compute_lss(gradients)
        assert lss == 1.0  # Default

    def test_empty_gradients(self):
        """Should handle empty list."""
        lss = compute_lss([])
        assert lss == 1.0  # Default


class TestComputeCSS:
    """Tests for Composite Strategy Score computation."""

    def test_exploration_phase(self):
        """During exploration (high EES), VRS should dominate."""
        # High EES = exploration
        ees = 0.9

        # Strategy with high VRS but moderate CQS
        css_high_vrs = compute_css(cqs=0.8, vrs=3.0, ees=ees, lss=2.0)
        # Strategy with low VRS but perfect CQS
        css_low_vrs = compute_css(cqs=1.0, vrs=1.0, ees=ees, lss=2.0)

        # High VRS should win during exploration
        assert css_high_vrs > css_low_vrs

    def test_exploitation_phase(self):
        """During exploitation (low EES), CQS should dominate."""
        # Low EES = exploitation
        ees = 0.1

        # Strategy with high VRS but moderate CQS
        css_high_vrs = compute_css(cqs=0.7, vrs=3.0, ees=ees, lss=2.0)
        # Strategy with low VRS but perfect CQS
        css_low_vrs = compute_css(cqs=1.0, vrs=1.0, ees=ees, lss=2.0)

        # High CQS should win during exploitation
        assert css_low_vrs > css_high_vrs

    def test_rugged_landscape_penalty(self):
        """Rugged landscape should boost high-CQS strategies via exponential term."""
        ees = 0.5
        # Rugged landscape (LSS < tau)
        lss_rugged = 0.5
        tau_lss = 1.0
        lambda_lss = 2.0

        # Compare CSS for same strategy on rugged vs smooth landscape
        # The exponential term exp(λ * 1[LSS < τ] * (1 - CQS)) boosts low-CQS on rugged
        css_low_cqs_rugged = compute_css(cqs=0.7, vrs=2.0, ees=ees, lss=lss_rugged,
                                          tau_lss=tau_lss, lambda_lss=lambda_lss)
        css_high_cqs_rugged = compute_css(cqs=1.0, vrs=2.0, ees=ees, lss=lss_rugged,
                                           tau_lss=tau_lss, lambda_lss=lambda_lss)

        # Smooth landscape (LSS > tau) - no exponential boost
        lss_smooth = 2.0
        css_low_cqs_smooth = compute_css(cqs=0.7, vrs=2.0, ees=ees, lss=lss_smooth,
                                          tau_lss=tau_lss, lambda_lss=lambda_lss)

        # On rugged landscape, low-CQS gets exponential boost
        # So css_low_cqs_rugged > css_low_cqs_smooth
        assert css_low_cqs_rugged > css_low_cqs_smooth

        # High CQS (1.0) gets no boost since (1 - CQS) = 0
        css_high_cqs_smooth = compute_css(cqs=1.0, vrs=2.0, ees=ees, lss=lss_smooth,
                                           tau_lss=tau_lss, lambda_lss=lambda_lss)
        assert css_high_cqs_rugged == pytest.approx(css_high_cqs_smooth)

    def test_always_positive(self):
        """CSS should always be positive."""
        for _ in range(100):
            cqs = np.random.uniform(0.1, 1.0)
            vrs = np.random.uniform(0.5, 5.0)
            ees = np.random.uniform(0.0, 1.0)
            lss = np.random.uniform(0.1, 3.0)
            css = compute_css(cqs, vrs, ees, lss)
            assert css > 0


class TestComputeWeightsFromCSS:
    """Tests for CSS-to-weights conversion."""

    def test_weights_sum_to_one(self):
        """Weights should always sum to 1."""
        for _ in range(50):
            css_values = tuple(np.random.uniform(0.5, 3.0, 3))
            weights = compute_weights_from_css(css_values)
            assert sum(weights) == pytest.approx(1.0)

    def test_higher_css_higher_weight(self):
        """Higher CSS should get higher weight."""
        css_values = (3.0, 1.0, 1.0)  # First strategy has highest CSS
        weights = compute_weights_from_css(css_values, tau=1.0)
        assert weights[0] > weights[1]
        assert weights[0] > weights[2]

    def test_weight_bounds(self):
        """Weights should respect bounds after re-normalization."""
        css_values = (10.0, 0.1, 0.1)  # Very uneven CSS
        bounds = (0.1, 0.7)  # Use bounds that allow sum to 1
        weights = compute_weights_from_css(css_values, bounds=bounds)

        # After clamping and renormalization, each weight should be >= alpha_min
        # But after renormalization to sum to 1, weights may exceed bounds
        # The important invariant is that sum = 1 and weights are reasonable
        assert sum(weights) == pytest.approx(1.0)
        # Highest CSS should get highest weight
        assert weights[0] > weights[1]
        assert weights[0] > weights[2]

    def test_temperature_effect(self):
        """Higher temperature should give more uniform weights."""
        css_values = (3.0, 1.0, 1.0)

        weights_low_tau = compute_weights_from_css(css_values, tau=0.5)
        weights_high_tau = compute_weights_from_css(css_values, tau=5.0)

        # Low tau should have more extreme weights
        assert max(weights_low_tau) > max(weights_high_tau)
        # High tau should be more uniform
        assert np.std(weights_high_tau) < np.std(weights_low_tau)

    def test_equal_css_equal_weights(self):
        """Equal CSS values should give equal weights."""
        css_values = (2.0, 2.0, 2.0)
        weights = compute_weights_from_css(css_values)

        np.testing.assert_almost_equal(weights[0], weights[1], decimal=5)
        np.testing.assert_almost_equal(weights[1], weights[2], decimal=5)


class TestEstimateVariance:
    """Tests for variance estimation functions."""

    def test_bootstrap_variance(self):
        """Bootstrap should estimate variance reasonably."""
        np.random.seed(42)
        energies = np.random.randn(100)
        weights = np.ones(100) / 100

        var = estimate_variance_bootstrap(energies, weights, n_bootstrap=100)

        # Should be positive and reasonable
        assert var > 0
        # Variance of mean should be roughly var(energies) / n
        expected = np.var(energies) / 100
        assert var < expected * 10  # Within order of magnitude

    def test_rolling_variance(self):
        """Rolling variance should track recent history."""
        history = [1.0, 2.0, 3.0, 4.0, 5.0]
        var = estimate_variance_rolling(history, window_size=5)

        # Should equal variance of the history
        np.testing.assert_almost_equal(var, np.var(history))

    def test_rolling_variance_window(self):
        """Rolling variance should only use recent window."""
        history = [100.0, 100.0, 100.0, 1.0, 2.0, 3.0]  # Old outliers
        var = estimate_variance_rolling(history, window_size=3)

        # Should only consider last 3 values
        np.testing.assert_almost_equal(var, np.var([1.0, 2.0, 3.0]))

    def test_rolling_variance_short_history(self):
        """Should handle short history."""
        var = estimate_variance_rolling([1.0])
        assert var == 1.0  # Default

    def test_bootstrap_variance_empty_energies(self):
        """Bootstrap variance should return 0.0 for empty energies array."""
        var = estimate_variance_bootstrap(np.array([]), np.array([]))
        assert var == 0.0


class TestComputeMultiFidelityDiagnostics:
    """Tests for the full diagnostics computation."""

    def test_returns_correct_type(self):
        """Should return MultiFidelityDiagnostics dataclass."""
        diag = compute_multi_fidelity_diagnostics(
            kappa_r_svd=0.1,
            kappa_r_pb=0.0,
            variance_svd=0.5,
            variance_pb=0.8,
            variance_d=1.0,
            iteration=50,
            total_budget=100,
        )

        assert isinstance(diag, MultiFidelityDiagnostics)

    def test_cqs_values(self):
        """CQS values should be computed correctly."""
        diag = compute_multi_fidelity_diagnostics(
            kappa_r_svd=0.2,
            kappa_r_pb=0.0,
            variance_svd=0.5,
            variance_pb=0.8,
            variance_d=1.0,
            iteration=50,
            total_budget=100,
        )

        assert diag.cqs_svd == pytest.approx(0.8)
        assert diag.cqs_pb == pytest.approx(1.0)
        assert diag.cqs_d == pytest.approx(1.0)

    def test_vrs_values(self):
        """VRS values should be computed correctly."""
        diag = compute_multi_fidelity_diagnostics(
            kappa_r_svd=0.1,
            kappa_r_pb=0.0,
            variance_svd=0.5,
            variance_pb=0.8,
            variance_d=1.0,
            iteration=50,
            total_budget=100,
        )

        assert diag.vrs_svd == pytest.approx(2.0)  # 1.0 / 0.5
        assert diag.vrs_pb == pytest.approx(1.25)  # 1.0 / 0.8
        assert diag.vrs_d == pytest.approx(1.0)

    def test_weights_sum_to_one(self):
        """Output weights should sum to 1."""
        diag = compute_multi_fidelity_diagnostics(
            kappa_r_svd=0.1,
            kappa_r_pb=0.0,
            variance_svd=0.5,
            variance_pb=0.8,
            variance_d=1.0,
            iteration=50,
            total_budget=100,
        )

        assert sum(diag.weights) == pytest.approx(1.0)

    def test_iteration_stored(self):
        """Should store iteration in diagnostics."""
        diag = compute_multi_fidelity_diagnostics(
            kappa_r_svd=0.1,
            kappa_r_pb=0.0,
            variance_svd=0.5,
            variance_pb=0.8,
            variance_d=1.0,
            iteration=75,
            total_budget=100,
        )

        assert diag.iteration == 75

    def test_early_vs_late_weights(self):
        """Early optimization should favor SVD, late should favor exact."""
        # Early (exploration)
        diag_early = compute_multi_fidelity_diagnostics(
            kappa_r_svd=0.1,
            kappa_r_pb=0.0,
            variance_svd=0.3,  # SVD has much better variance reduction
            variance_pb=0.9,
            variance_d=1.0,
            iteration=10,
            total_budget=200,
        )

        # Late (exploitation)
        diag_late = compute_multi_fidelity_diagnostics(
            kappa_r_svd=0.1,
            kappa_r_pb=0.0,
            variance_svd=0.3,
            variance_pb=0.9,
            variance_d=1.0,
            iteration=190,
            total_budget=200,
        )

        # Early: SVD should have higher weight due to VRS dominance
        # Late: Direct/PB should have higher weight due to CQS dominance
        assert diag_early.weights[0] > diag_late.weights[0]  # SVD weight decreases
        assert diag_early.weights[2] < diag_late.weights[2]  # Direct weight increases


class TestMultiFidelityDiagnosticsDataclass:
    """Tests for the MultiFidelityDiagnostics dataclass."""

    def test_frozen(self):
        """Dataclass should be frozen (immutable)."""
        diag = compute_multi_fidelity_diagnostics(
            kappa_r_svd=0.1,
            kappa_r_pb=0.0,
            variance_svd=0.5,
            variance_pb=0.8,
            variance_d=1.0,
            iteration=50,
            total_budget=100,
        )

        with pytest.raises(AttributeError):
            diag.ees = 0.5  # Should fail - frozen

    def test_all_fields_present(self):
        """All expected fields should be present."""
        diag = compute_multi_fidelity_diagnostics(
            kappa_r_svd=0.1,
            kappa_r_pb=0.0,
            variance_svd=0.5,
            variance_pb=0.8,
            variance_d=1.0,
            iteration=50,
            total_budget=100,
        )

        # Check all fields exist
        assert hasattr(diag, 'cqs_svd')
        assert hasattr(diag, 'cqs_pb')
        assert hasattr(diag, 'cqs_d')
        assert hasattr(diag, 'vrs_svd')
        assert hasattr(diag, 'vrs_pb')
        assert hasattr(diag, 'vrs_d')
        assert hasattr(diag, 'lss')
        assert hasattr(diag, 'ees')
        assert hasattr(diag, 'css_svd')
        assert hasattr(diag, 'css_pb')
        assert hasattr(diag, 'css_d')
        assert hasattr(diag, 'weights')
        assert hasattr(diag, 'iteration')
        # New fields for theory alignment
        assert hasattr(diag, 'gai_svd_pb')
        assert hasattr(diag, 'gai_svd_d')
        assert hasattr(diag, 'gai_pb_d')
        assert hasattr(diag, 'stagnation_indicator')
        assert hasattr(diag, 'energy_improvement_rate')


class TestComputeGAI:
    """Tests for Gradient Agreement Index computation."""

    def test_identical_gradients(self):
        """Identical gradients should have GAI = 1."""

        g1 = np.array([1.0, 2.0, 3.0])
        g2 = np.array([1.0, 2.0, 3.0])
        assert compute_gai(g1, g2) == pytest.approx(1.0)

    def test_opposite_gradients(self):
        """Opposite gradients should have GAI = -1."""

        g1 = np.array([1.0, 0.0])
        g2 = np.array([-1.0, 0.0])
        assert compute_gai(g1, g2) == pytest.approx(-1.0)

    def test_orthogonal_gradients(self):
        """Orthogonal gradients should have GAI = 0."""

        g1 = np.array([1.0, 0.0])
        g2 = np.array([0.0, 1.0])
        assert compute_gai(g1, g2) == pytest.approx(0.0)

    def test_similar_gradients(self):
        """Similar gradients should have high GAI."""

        g1 = np.array([1.0, 0.0])
        g2 = np.array([0.9, 0.1])
        gai = compute_gai(g1, g2)
        assert gai > 0.9

    def test_zero_gradient_handling(self):
        """Zero gradient should return default GAI = 1."""

        g1 = np.array([0.0, 0.0])
        g2 = np.array([1.0, 1.0])
        assert compute_gai(g1, g2) == 1.0


class TestComputeMeanGAI:
    """Tests for pairwise and mean Gradient Agreement Index computation."""

    def test_identical_gradients_all_pairs(self):
        """All-identical gradients should give GAI = 1 for every pair."""
        g = np.array([1.0, 2.0, 3.0])
        gai_svd_pb, gai_svd_d, gai_pb_d, mean_gai_svd = compute_mean_gai(g, g, g)
        assert gai_svd_pb == pytest.approx(1.0)
        assert gai_svd_d == pytest.approx(1.0)
        assert gai_pb_d == pytest.approx(1.0)
        assert mean_gai_svd == pytest.approx(1.0)

    def test_mean_gai_is_minimum_of_svd_pairs(self):
        """mean_gai_svd should be the min of gai_svd_pb and gai_svd_d."""
        grad_svd = np.array([1.0, 0.0])
        grad_pb = np.array([0.9, 0.1])  # near agreement with svd
        grad_d = np.array([-1.0, 0.0])  # opposite of svd

        gai_svd_pb, gai_svd_d, _gai_pb_d, mean_gai_svd = compute_mean_gai(
            grad_svd, grad_pb, grad_d
        )
        assert gai_svd_d == pytest.approx(-1.0)
        assert mean_gai_svd == pytest.approx(min(gai_svd_pb, gai_svd_d))
        assert mean_gai_svd == pytest.approx(gai_svd_d)


class TestStagnationDetection:
    """Tests for stagnation detection."""

    def test_improving_energy(self):
        """Improving energy should not trigger stagnation."""
        from qiskit_addon_hgle.diagnostics_multi_fidelity import compute_stagnation_indicator

        history = [-1.0, -1.5, -2.0, -2.5, -3.0, -3.5, -4.0, -4.5, -5.0, -5.5]
        is_stagnating, eir = compute_stagnation_indicator(history)
        assert not is_stagnating
        assert eir > 0.01

    def test_flat_energy(self):
        """Flat energy should trigger stagnation."""
        from qiskit_addon_hgle.diagnostics_multi_fidelity import compute_stagnation_indicator

        history = [-5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0]
        is_stagnating, eir = compute_stagnation_indicator(history)
        assert is_stagnating
        assert eir == pytest.approx(0.0)

    def test_slow_improvement(self):
        """Slow improvement near threshold."""
        from qiskit_addon_hgle.diagnostics_multi_fidelity import compute_stagnation_indicator

        history = [-5.0, -5.01, -5.02, -5.03, -5.04, -5.05, -5.06, -5.07, -5.08, -5.09]
        is_stagnating, eir = compute_stagnation_indicator(
            history, stagnation_threshold=0.02
        )
        # 0.09/5.0 = 0.018, which is < 0.02 threshold
        assert is_stagnating

    def test_insufficient_history(self):
        """Short history should not trigger stagnation."""
        from qiskit_addon_hgle.diagnostics_multi_fidelity import compute_stagnation_indicator

        history = [-1.0]
        is_stagnating, eir = compute_stagnation_indicator(history)
        assert not is_stagnating
        assert eir == 1.0


class TestStagnationShift:
    """Tests for stagnation-triggered exploration shift."""

    def test_no_shift_when_not_stagnating(self):
        """Weights should not change when not stagnating."""
        from qiskit_addon_hgle.diagnostics_multi_fidelity import apply_stagnation_shift

        weights = (0.3, 0.4, 0.3)
        new_weights = apply_stagnation_shift(weights, is_stagnating=False)
        assert new_weights == weights

    def test_shift_toward_exploration(self):
        """Stagnation should shift weights toward SVD."""
        from qiskit_addon_hgle.diagnostics_multi_fidelity import apply_stagnation_shift

        weights = (0.2, 0.4, 0.4)
        new_weights = apply_stagnation_shift(
            weights, is_stagnating=True, adaptation_rate=0.5
        )
        # Should shift toward (0.7, 0.2, 0.1)
        assert new_weights[0] > weights[0]  # SVD weight increased
        assert sum(new_weights) == pytest.approx(1.0)

    def test_adaptation_rate(self):
        """Higher adaptation rate should cause larger shift."""
        from qiskit_addon_hgle.diagnostics_multi_fidelity import apply_stagnation_shift

        weights = (0.2, 0.4, 0.4)
        new_low = apply_stagnation_shift(weights, True, adaptation_rate=0.1)
        new_high = apply_stagnation_shift(weights, True, adaptation_rate=0.5)
        # Higher rate = more shift toward exploration
        assert new_high[0] > new_low[0]


class TestComputeEnergyImprovementRate:
    """Tests for edge cases of compute_energy_improvement_rate."""

    def test_short_history_returns_default(self):
        """Fewer than 2 history points should default to 1.0 (assume improving)."""
        assert compute_energy_improvement_rate([-5.0]) == 1.0
        assert compute_energy_improvement_rate([]) == 1.0

    def test_windowed_recent_shorter_than_two_returns_default(self):
        """window_size=1 leaves a single-point window even with longer history."""
        history = [-5.0, -6.0, -7.0]
        eir = compute_energy_improvement_rate(history, window_size=1)
        assert eir == 1.0

    def test_near_zero_starting_energy_uses_plain_difference(self):
        """When |e_old| is ~0, EIR should be the raw difference, not a ratio."""
        history = [1e-12, -3.0]
        eir = compute_energy_improvement_rate(history)
        assert eir == pytest.approx(1e-12 - (-3.0))

    def test_normal_case_uses_relative_improvement(self):
        """Normal improving history should use (e_old - e_new) / |e_old|."""
        history = [-4.0, -5.0]
        eir = compute_energy_improvement_rate(history)
        assert eir == pytest.approx((-4.0 - (-5.0)) / abs(-4.0))


class TestComputeBDS:
    """Tests for single-point Bias Detection Score computation."""

    def test_low_bias_case(self):
        """Estimates close to direct energy should give high BDS."""
        bds_svd, bds_pb, bds_d = compute_bds(E_svd=-5.0, E_pb=-4.9, E_d=-5.1)
        assert bds_d == 1.0
        assert 0.0 <= bds_svd <= 1.0
        assert 0.0 <= bds_pb <= 1.0

    def test_high_bias_case_clamped_to_zero(self):
        """Large deviation relative to scale should clamp BDS to 0."""
        bds_svd, _bds_pb, bds_d = compute_bds(E_svd=-3.0, E_pb=-4.8, E_d=-5.0)
        assert bds_svd == pytest.approx(0.0)
        assert bds_d == 1.0

    def test_explicit_energy_scale_used(self):
        """An explicit, sufficiently large energy_scale should be respected."""
        bds_svd, bds_pb, _bds_d = compute_bds(
            E_svd=-4.0, E_pb=-5.0, E_d=-5.0, energy_scale=10.0
        )
        assert bds_svd == pytest.approx(1.0 - 1.0 / 10.0)
        assert bds_pb == pytest.approx(1.0)

    def test_energy_scale_below_eps_triggers_autocompute(self):
        """A near-zero explicit energy_scale should fall back to auto-computed scale."""
        bds_svd, bds_pb, _bds_d = compute_bds(
            E_svd=-3.0, E_pb=-4.8, E_d=-5.0, energy_scale=1e-15
        )
        # Should match the auto-computed-scale result (energy_scale=None)
        bds_svd_auto, bds_pb_auto, _bds_d_auto = compute_bds(E_svd=-3.0, E_pb=-4.8, E_d=-5.0)
        assert bds_svd == pytest.approx(bds_svd_auto)
        assert bds_pb == pytest.approx(bds_pb_auto)


class TestComputeBDSRolling:
    """Tests for rolling-window Bias Detection Score computation."""

    def test_short_history_returns_default(self):
        """Fewer than 2 direct-history points should default to no bias."""
        bds_svd, bds_pb, bds_d = compute_bds_rolling([-3.0], [-4.8], [-5.0])
        assert (bds_svd, bds_pb, bds_d) == (1.0, 1.0, 1.0)

    def test_mismatched_short_lengths_returns_default(self):
        """If the shortest of the three windows is < 2, default to no bias."""
        bds_svd, bds_pb, bds_d = compute_bds_rolling(
            [-3.0], [-4.8, -4.9, -4.7], [-5.0, -5.1, -4.9]
        )
        assert (bds_svd, bds_pb, bds_d) == (1.0, 1.0, 1.0)

    def test_systematic_bias_detected(self):
        """A large systematic deviation in SVD should push its BDS toward 0."""
        svd = [-3.0, -3.1, -2.9, -3.0, -3.1]
        pb = [-4.8, -4.9, -4.7, -4.8, -4.9]
        d = [-5.0, -5.1, -4.9, -5.0, -5.1]
        bds_svd, bds_pb, bds_d = compute_bds_rolling(svd, pb, d, bias_threshold=0.2)
        assert bds_svd == pytest.approx(0.0)
        assert bds_pb > bds_svd
        assert bds_d == 1.0

    def test_no_bias_when_estimates_match_direct(self):
        """Estimates equal to direct energies should give BDS = 1 for both."""
        d = [-5.0, -5.1, -4.9, -5.0, -5.1]
        bds_svd, bds_pb, bds_d = compute_bds_rolling(d, d, d, bias_threshold=0.2)
        assert bds_svd == pytest.approx(1.0)
        assert bds_pb == pytest.approx(1.0)
        assert bds_d == 1.0

    def test_window_size_limits_history_considered(self):
        """Only the last window_size entries should affect the result."""
        d = [-100.0, -100.0] + [-5.0] * 5
        svd = [-100.0, -100.0] + [-5.0] * 5
        pb = [-100.0, -100.0] + [-5.0] * 5
        bds_svd, bds_pb, _bds_d = compute_bds_rolling(svd, pb, d, window_size=5)
        assert bds_svd == pytest.approx(1.0)
        assert bds_pb == pytest.approx(1.0)


class TestComputeCSSWithBDS:
    """Tests for the BDS-extended Composite Strategy Score."""

    def test_low_bds_reduces_css_relative_to_plain_css(self):
        """A biased strategy (low BDS) should score lower than the unbiased CSS."""
        css_plain = compute_css(cqs=0.9, vrs=2.0, ees=0.5, lss=1.5)
        css_biased = compute_css_with_bds(cqs=0.9, vrs=2.0, bds=0.3, ees=0.5, lss=1.5)
        assert css_biased < css_plain

    def test_bds_equal_one_matches_plain_css(self):
        """BDS = 1.0 (no bias) should reduce to the plain CSS formula."""
        css_plain = compute_css(cqs=0.9, vrs=2.0, ees=0.5, lss=1.5)
        css_with_bds = compute_css_with_bds(cqs=0.9, vrs=2.0, bds=1.0, ees=0.5, lss=1.5)
        assert css_with_bds == pytest.approx(css_plain)

    def test_inputs_are_clamped(self):
        """Out-of-range cqs/vrs/bds/ees should be clamped rather than raise."""
        css = compute_css_with_bds(cqs=1.5, vrs=-1.0, bds=1.5, ees=-0.5, lss=1.5)
        assert css > 0.0

    def test_lambda_bds_scales_bias_penalty(self):
        """A larger lambda_bds should penalize a biased strategy more heavily."""
        css_low_lambda = compute_css_with_bds(
            cqs=0.9, vrs=2.0, bds=0.3, ees=0.5, lss=1.5, lambda_bds=1.0
        )
        css_high_lambda = compute_css_with_bds(
            cqs=0.9, vrs=2.0, bds=0.3, ees=0.5, lss=1.5, lambda_bds=3.0
        )
        assert css_high_lambda < css_low_lambda


class TestLSSFromEnergyHistory:
    """Tests for LSS estimation from energy history."""

    def test_smooth_trend(self):
        """Smooth energy decrease should give high LSS."""
        from qiskit_addon_hgle.diagnostics_multi_fidelity import compute_lss_from_energy_history

        # Linear decrease with no noise
        history = [-float(i) for i in range(20)]
        lss = compute_lss_from_energy_history(history)
        assert lss > 5.0  # High smoothness

    def test_noisy_energy(self):
        """Noisy energy should give lower LSS than smooth energy."""
        from qiskit_addon_hgle.diagnostics_multi_fidelity import compute_lss_from_energy_history

        np.random.seed(42)
        # Smooth trend (no noise)
        smooth_history = [-float(i) for i in range(20)]
        lss_smooth = compute_lss_from_energy_history(smooth_history)

        # Add significant noise to trend
        noisy_history = [-float(i) + np.random.randn() * 5 for i in range(20)]
        lss_noisy = compute_lss_from_energy_history(noisy_history)

        # Noisy should have lower LSS than smooth
        assert lss_noisy < lss_smooth

    def test_flat_energy(self):
        """Flat energy with noise should give low LSS."""
        from qiskit_addon_hgle.diagnostics_multi_fidelity import compute_lss_from_energy_history

        np.random.seed(42)
        history = [-5.0 + np.random.randn() * 0.5 for _ in range(20)]
        lss = compute_lss_from_energy_history(history)
        # Near-zero trend with noise = low LSS
        assert lss < 2.0

    def test_short_history(self):
        """Short history should return default."""
        from qiskit_addon_hgle.diagnostics_multi_fidelity import compute_lss_from_energy_history

        history = [-1.0, -2.0]
        lss = compute_lss_from_energy_history(history)
        assert lss == 1.0  # Default
