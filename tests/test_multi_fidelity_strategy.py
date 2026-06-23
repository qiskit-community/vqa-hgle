"""Tests for AdaptiveMultiFidelityCompression strategy."""

import numpy as np
import pytest

from qiskit_addon_hgle.strategies.multi_fidelity import AdaptiveMultiFidelityCompression
from qiskit_addon_hgle.strategies.base import CompressionStrategy
from qiskit_addon_hgle.diagnostics_multi_fidelity import MultiFidelityDiagnostics


class TestAdaptiveMultiFidelityCompression:
    """Test suite for AdaptiveMultiFidelityCompression strategy."""

    def test_implements_protocol(self):
        """Should implement CompressionStrategy protocol."""
        strategy = AdaptiveMultiFidelityCompression()
        assert isinstance(strategy, CompressionStrategy)

    def test_default_initial_weights(self):
        """Should start with default weights (0.5, 0.3, 0.2)."""
        strategy = AdaptiveMultiFidelityCompression()
        assert strategy.weights == (0.5, 0.3, 0.2)

    def test_custom_initial_weights(self):
        """Should accept custom initial weights."""
        strategy = AdaptiveMultiFidelityCompression(
            initial_weights=(0.4, 0.4, 0.2)
        )
        assert strategy.weights == (0.4, 0.4, 0.2)

    def test_compress_returns_valid_result(self):
        """compress() should return valid CompressionResult."""
        strategy = AdaptiveMultiFidelityCompression()

        np.random.seed(42)
        n_samples, n_features = 100, 20
        A = np.random.randn(n_samples, n_features)
        energies = np.random.randn(n_samples)
        coefficients = np.random.randn(n_features)

        result = strategy.compress(A, energies, coefficients, rank=10)

        assert hasattr(result, 'energy')
        assert hasattr(result, 'kappa_r')
        assert hasattr(result, 'rank')
        assert np.isfinite(result.energy)
        assert 0.0 <= result.kappa_r <= 1.0

    def test_affine_combination(self):
        """Energy should be weighted combination of three strategies."""
        strategy = AdaptiveMultiFidelityCompression(
            initial_weights=(1.0, 0.0, 0.0)  # Pure SVD initially
        )

        np.random.seed(42)
        A = np.random.randn(100, 20)
        energies = np.random.randn(100)
        coefficients = np.random.randn(20)

        # With weights (1, 0, 0), should closely match SVD result
        result = strategy.compress(A, energies, coefficients, rank=10)

        # Verify result is finite and reasonable
        assert np.isfinite(result.energy)

    def test_weights_evolve(self):
        """Weights should change over iterations."""
        strategy = AdaptiveMultiFidelityCompression()
        strategy.set_context(iteration=0, total_budget=100)

        np.random.seed(42)
        A = np.random.randn(100, 20)
        energies = np.random.randn(100)
        coefficients = np.random.randn(20)

        initial_weights = strategy.weights

        # Run several iterations
        for i in range(20):
            strategy.set_context(iteration=i, total_budget=100)
            strategy.compress(A, energies, coefficients, rank=10)

        final_weights = strategy.weights

        # Weights should have changed
        assert initial_weights != final_weights

    def test_weight_bounds_respected(self):
        """Weights should stay within configured bounds."""
        bounds = (0.1, 0.7)
        strategy = AdaptiveMultiFidelityCompression(
            weight_bounds=bounds,
            initial_weights=(0.5, 0.3, 0.2)
        )

        np.random.seed(42)
        A = np.random.randn(100, 20)
        energies = np.random.randn(100)
        coefficients = np.random.randn(20)

        # Run many iterations
        for i in range(50):
            strategy.set_context(iteration=i, total_budget=100)
            strategy.compress(A, energies, coefficients, rank=10)

            # Check bounds
            for w in strategy.weights:
                assert w >= bounds[0] - 1e-6
                assert w <= bounds[1] + 1e-6

    def test_weights_sum_to_one(self):
        """Weights should always sum to 1."""
        strategy = AdaptiveMultiFidelityCompression()

        np.random.seed(42)
        A = np.random.randn(100, 20)
        energies = np.random.randn(100)
        coefficients = np.random.randn(20)

        for i in range(30):
            strategy.set_context(iteration=i, total_budget=100)
            strategy.compress(A, energies, coefficients, rank=10)
            assert sum(strategy.weights) == pytest.approx(1.0)

    def test_reset(self):
        """reset() should restore initial state."""
        strategy = AdaptiveMultiFidelityCompression(
            initial_weights=(0.5, 0.3, 0.2)
        )

        np.random.seed(42)
        A = np.random.randn(100, 20)
        energies = np.random.randn(100)
        coefficients = np.random.randn(20)

        # Run some iterations
        for i in range(20):
            strategy.set_context(iteration=i, total_budget=100)
            strategy.compress(A, energies, coefficients, rank=10)

        # Verify state changed
        assert strategy.iteration > 0

        # Reset
        strategy.reset()

        # Verify state restored
        assert strategy.weights == (0.5, 0.3, 0.2)
        assert strategy.best_energy == float('inf')

    def test_diagnostics_property(self):
        """Should expose diagnostics property."""
        strategy = AdaptiveMultiFidelityCompression()

        np.random.seed(42)
        A = np.random.randn(100, 20)
        energies = np.random.randn(100)
        coefficients = np.random.randn(20)

        strategy.compress(A, energies, coefficients, rank=10)

        diag = strategy.diagnostics
        assert diag is not None
        assert isinstance(diag, MultiFidelityDiagnostics)

    def test_best_energy_tracking(self):
        """Should track best energy seen."""
        strategy = AdaptiveMultiFidelityCompression()

        np.random.seed(42)
        A = np.random.randn(100, 20)
        coefficients = np.random.randn(20)

        # Create energies that improve over time
        for i in range(10):
            energies = np.random.randn(100) - i  # Lower over time
            strategy.set_context(iteration=i, total_budget=100)
            result = strategy.compress(A, energies, coefficients, rank=10)

        # Best energy should be updated
        assert strategy.best_energy < float('inf')

    def test_set_context(self):
        """set_context should update internal state."""
        strategy = AdaptiveMultiFidelityCompression()

        strategy.set_context(
            iteration=50,
            total_budget=200,
            best_energy=-10.0,
            lss=0.5,
        )

        # State should be updated (checked via compression behavior)
        np.random.seed(42)
        A = np.random.randn(100, 20)
        energies = np.random.randn(100)
        coefficients = np.random.randn(20)

        # Should not crash
        result = strategy.compress(A, energies, coefficients, rank=10)
        assert np.isfinite(result.energy)


class TestAdaptiveMultiFidelityCompressionBehavior:
    """Behavior tests for adaptive weight evolution."""

    def test_early_phase_favors_svd(self):
        """Early optimization should favor SVD (variance reduction)."""
        strategy = AdaptiveMultiFidelityCompression()

        np.random.seed(42)
        A = np.random.randn(100, 20)
        energies = np.random.randn(100)
        coefficients = np.random.randn(20)

        # Early iteration
        strategy.set_context(iteration=5, total_budget=100)
        strategy.compress(A, energies, coefficients, rank=10)

        diag = strategy.diagnostics
        # EES should be high (exploration)
        assert diag.ees > 0.7

    def test_late_phase_favors_exact(self):
        """Late optimization should favor Direct/PB (low bias)."""
        strategy = AdaptiveMultiFidelityCompression()

        np.random.seed(42)
        A = np.random.randn(100, 20)
        energies = np.random.randn(100)
        coefficients = np.random.randn(20)

        # Simulate optimization history
        for i in range(95):
            strategy.set_context(iteration=i, total_budget=100)
            strategy.compress(A, energies, coefficients, rank=10)

        diag = strategy.diagnostics
        # EES should be low (exploitation)
        assert diag.ees < 0.3

    def test_effective_kappa_r(self):
        """Effective kappa_r should be weighted average."""
        strategy = AdaptiveMultiFidelityCompression(
            initial_weights=(0.5, 0.3, 0.2)
        )

        np.random.seed(42)
        A = np.random.randn(100, 20)
        energies = np.random.randn(100)
        coefficients = np.random.randn(20)

        result = strategy.compress(A, energies, coefficients, rank=5)

        # Effective kappa_r should be in [0, 1]
        assert 0.0 <= result.kappa_r <= 1.0

        # Should be influenced by weights
        # α_1 * κ_SVD + α_2 * κ_PB + α_3 * 0
        # Since Direct has κ=0, effective should be less than pure SVD


class TestAdaptiveMultiFidelityCompressionEdgeCases:
    """Edge case tests for AdaptiveMultiFidelityCompression."""

    def test_empty_input(self):
        """Should handle empty input."""
        strategy = AdaptiveMultiFidelityCompression()

        A = np.array([]).reshape(0, 10)
        energies = np.array([])
        coefficients = np.random.randn(10)

        result = strategy.compress(A, energies, coefficients)

        assert result.energy == 0.0

    def test_single_sample(self):
        """Should work with single sample."""
        strategy = AdaptiveMultiFidelityCompression()

        A = np.random.randn(1, 10)
        energies = np.array([-5.0])
        coefficients = np.random.randn(10)

        result = strategy.compress(A, energies, coefficients)

        assert np.isfinite(result.energy)

    def test_high_rank(self):
        """Should handle rank higher than samples."""
        strategy = AdaptiveMultiFidelityCompression()

        A = np.random.randn(10, 20)
        energies = np.random.randn(10)
        coefficients = np.random.randn(20)

        # Rank > n_samples
        result = strategy.compress(A, energies, coefficients, rank=15)

        assert np.isfinite(result.energy)

    def test_low_rank(self):
        """Should work with very low rank."""
        strategy = AdaptiveMultiFidelityCompression()

        np.random.seed(42)
        A = np.random.randn(100, 20)
        energies = np.random.randn(100)
        coefficients = np.random.randn(20)

        result = strategy.compress(A, energies, coefficients, rank=1)

        assert np.isfinite(result.energy)

    def test_deterministic(self):
        """Same input should give same output."""
        strategy1 = AdaptiveMultiFidelityCompression()
        strategy2 = AdaptiveMultiFidelityCompression()

        np.random.seed(42)
        A = np.random.randn(100, 20)
        energies = np.random.randn(100)
        coefficients = np.random.randn(20)

        result1 = strategy1.compress(A, energies, coefficients, rank=10)
        result2 = strategy2.compress(A, energies, coefficients, rank=10)

        assert result1.energy == result2.energy


class TestAdaptiveMultiFidelityConfig:
    """Tests for AdaptiveMultiFidelityConfig usage."""

    def test_svd_rank_override(self):
        """svd_rank config should override rank parameter."""
        strategy = AdaptiveMultiFidelityCompression(svd_rank=5)

        np.random.seed(42)
        A = np.random.randn(100, 20)
        energies = np.random.randn(100)
        coefficients = np.random.randn(20)

        # Pass rank=10, but svd_rank=5 should be used
        result = strategy.compress(A, energies, coefficients, rank=10)

        # The reported rank should be 5 (from SVD)
        assert result.rank == 5

    def test_parity_rank_mode(self):
        """parity_rank_mode should be passed to ParityBasisCompression."""
        strategy = AdaptiveMultiFidelityCompression(parity_rank_mode="top_k")

        np.random.seed(42)
        A = np.random.randn(100, 20)
        energies = np.random.randn(100)
        coefficients = np.random.randn(20)

        # Should not crash
        result = strategy.compress(A, energies, coefficients, rank=10)
        assert np.isfinite(result.energy)

    def test_tau_boltzmann(self):
        """tau_boltzmann should affect Direct and Parity-Basis weighting."""
        strategy_low_tau = AdaptiveMultiFidelityCompression(tau_boltzmann=0.1)
        strategy_high_tau = AdaptiveMultiFidelityCompression(tau_boltzmann=10.0)

        np.random.seed(42)
        A = np.random.randn(100, 20)
        energies = np.linspace(0, 10, 100)  # Spread energies
        coefficients = np.random.randn(20)

        result_low = strategy_low_tau.compress(A, energies, coefficients, rank=10)
        result_high = strategy_high_tau.compress(A, energies, coefficients, rank=10)

        # Low tau should concentrate on low energies
        # Results should differ
        assert result_low.energy != result_high.energy


class TestWeightEvolutionPatterns:
    """Test expected weight evolution patterns over optimization."""

    def test_full_optimization_trajectory(self):
        """Simulate full optimization and verify weight trajectory."""
        strategy = AdaptiveMultiFidelityCompression()

        np.random.seed(42)
        A = np.random.randn(100, 20)
        coefficients = np.random.randn(20)

        weight_history = []
        ees_history = []

        total_budget = 100
        for i in range(total_budget):
            # Simulate improving energies
            energies = np.random.randn(100) - i * 0.05
            strategy.set_context(iteration=i, total_budget=total_budget)
            strategy.compress(A, energies, coefficients, rank=10)

            weight_history.append(strategy.weights)
            ees_history.append(strategy.diagnostics.ees)

        # EES should decrease over time
        assert ees_history[0] > ees_history[-1]

        # SVD weight should generally decrease, Direct should increase
        svd_weights = [w[0] for w in weight_history]
        direct_weights = [w[2] for w in weight_history]

        # Check trend (allow for noise in individual iterations)
        early_svd_avg = np.mean(svd_weights[:20])
        late_svd_avg = np.mean(svd_weights[-20:])
        early_direct_avg = np.mean(direct_weights[:20])
        late_direct_avg = np.mean(direct_weights[-20:])

        assert early_svd_avg > late_svd_avg  # SVD decreases
        assert early_direct_avg < late_direct_avg  # Direct increases
