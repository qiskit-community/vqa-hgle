# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for DirectCompression strategy."""

import numpy as np

from vqa_hgle.strategies.base import CompressionStrategy
from vqa_hgle.strategies.direct import DirectCompression


class TestDirectCompression:
    """Test suite for DirectCompression strategy."""

    def test_implements_protocol(self):
        """DirectCompression should implement CompressionStrategy protocol."""
        strategy = DirectCompression()
        assert isinstance(strategy, CompressionStrategy)

    def test_kappa_r_always_zero(self):
        """Direct compression should always return kappa_r = 0."""
        strategy = DirectCompression()

        # Create test data
        n_samples, n_features = 100, 20
        A = np.random.randn(n_samples, n_features)
        energies = np.random.randn(n_samples)
        coefficients = np.random.randn(n_features)

        result = strategy.compress(A, energies, coefficients)

        assert result.kappa_r == 0.0

    def test_kappa_r_zero_with_rank_parameter(self):
        """kappa_r should be 0 regardless of rank parameter (ignored)."""
        strategy = DirectCompression()

        A = np.random.randn(50, 10)
        energies = np.random.randn(50)
        coefficients = np.random.randn(10)

        # Try various rank settings - all should give kappa_r = 0
        for rank in [1, 5, 10, None]:
            result = strategy.compress(A, energies, coefficients, rank=rank)
            assert result.kappa_r == 0.0

    def test_boltzmann_weighting(self):
        """Energy should be weighted mean with Boltzmann weights."""
        strategy = DirectCompression(tau=1.0)

        n_samples = 100
        A = np.random.randn(n_samples, 10)
        # Create energies where low values should dominate
        energies = np.arange(n_samples, dtype=float)
        coefficients = np.random.randn(10)

        result = strategy.compress(A, energies, coefficients)

        # With tau=1.0 and energies from 0 to 99,
        # low energies should have much higher weight
        # So the weighted mean should be closer to low values
        assert result.energy < np.mean(energies)

    def test_uniform_energies(self):
        """With uniform energies, result should equal that energy."""
        strategy = DirectCompression(tau=1.0)

        n_samples = 100
        A = np.random.randn(n_samples, 10)
        constant_energy = -5.0
        energies = np.full(n_samples, constant_energy)
        coefficients = np.random.randn(10)

        result = strategy.compress(A, energies, coefficients)

        np.testing.assert_almost_equal(result.energy, constant_energy)

    def test_tau_parameter_ignored(self):
        """Test that tau parameter is ignored (count-proportional weights used).

        DirectCompression now uses count-proportional weights regardless of tau
        to ensure consistency with LeverageCompression at full rank. The tau
        parameter is kept for API compatibility but has no effect.
        """
        n_samples = 50
        A = np.random.randn(n_samples, 10)
        # Use negative energies so lower = better (like real optimization)
        energies = -np.linspace(0, 10, n_samples)  # -10 to 0
        coefficients = np.random.randn(10)

        # Different tau values should give the SAME results (tau is ignored)
        strategy_low = DirectCompression(tau=0.1)
        result_low = strategy_low.compress(A, energies, coefficients)

        strategy_high = DirectCompression(tau=10.0)
        result_high = strategy_high.compress(A, energies, coefficients)

        # Results should be identical (tau is ignored, count-proportional weights used)
        assert result_low.energy == result_high.energy
        np.testing.assert_array_equal(result_low.leverage_scores, result_high.leverage_scores)

    def test_empty_input(self):
        """Should handle empty input gracefully."""
        strategy = DirectCompression()

        A = np.array([]).reshape(0, 10)
        energies = np.array([])
        coefficients = np.random.randn(10)

        result = strategy.compress(A, energies, coefficients)

        assert result.energy == 0.0
        assert result.kappa_r == 0.0
        assert len(result.leverage_scores) == 0

    def test_single_sample(self):
        """Should work with single sample."""
        strategy = DirectCompression()

        A = np.random.randn(1, 10)
        energies = np.array([-5.0])
        coefficients = np.random.randn(10)

        result = strategy.compress(A, energies, coefficients)

        # Single sample should return that energy
        np.testing.assert_almost_equal(result.energy, -5.0)
        assert result.kappa_r == 0.0

    def test_leverage_scores_are_weights(self):
        """Leverage scores should be the Boltzmann weights."""
        strategy = DirectCompression(tau=1.0)

        n_samples = 20
        A = np.random.randn(n_samples, 10)
        energies = np.random.randn(n_samples)
        coefficients = np.random.randn(10)

        result = strategy.compress(A, energies, coefficients)

        # Leverage scores should sum to 1 (normalized weights)
        np.testing.assert_almost_equal(np.sum(result.leverage_scores), 1.0)
        assert len(result.leverage_scores) == n_samples

    def test_rank_is_n_features(self):
        """Rank should equal n_features (full rank)."""
        strategy = DirectCompression()

        n_features = 15
        A = np.random.randn(50, n_features)
        energies = np.random.randn(50)
        coefficients = np.random.randn(n_features)

        result = strategy.compress(A, energies, coefficients)

        assert result.rank == n_features

    def test_no_singular_values(self):
        """No SVD performed, so singular_values should be empty."""
        strategy = DirectCompression()

        A = np.random.randn(50, 10)
        energies = np.random.randn(50)
        coefficients = np.random.randn(10)

        result = strategy.compress(A, energies, coefficients)

        assert len(result.singular_values) == 0

    def test_deterministic(self):
        """Same input should give same output."""
        strategy = DirectCompression(tau=1.0)

        np.random.seed(42)
        A = np.random.randn(50, 10)
        energies = np.random.randn(50)
        coefficients = np.random.randn(10)

        result1 = strategy.compress(A, energies, coefficients)
        result2 = strategy.compress(A, energies, coefficients)

        assert result1.energy == result2.energy
        np.testing.assert_array_equal(result1.leverage_scores, result2.leverage_scores)


class TestDirectCompressionEdgeCases:
    """Edge case tests for DirectCompression."""

    def test_large_energy_values(self):
        """Should handle large energy values without overflow."""
        strategy = DirectCompression(tau=1.0)

        n_samples = 100
        A = np.random.randn(n_samples, 10)
        # Large positive and negative energies (must match n_samples)
        energies = np.array(list(range(-1000, -950)) + list(range(950, 1000)))
        assert len(energies) == n_samples  # Ensure consistency
        coefficients = np.random.randn(10)

        result = strategy.compress(A, energies, coefficients)

        # Should not be NaN or Inf
        assert np.isfinite(result.energy)

    def test_identical_energies_numerical_stability(self):
        """Should be stable when all energies are identical."""
        strategy = DirectCompression(tau=1.0)

        A = np.random.randn(100, 10)
        energies = np.full(100, -12345.6789)
        coefficients = np.random.randn(10)

        result = strategy.compress(A, energies, coefficients)

        np.testing.assert_almost_equal(result.energy, -12345.6789, decimal=4)

    def test_very_small_tau(self):
        """Very small tau gives nearly uniform weights (approaches mean)."""
        strategy = DirectCompression(tau=0.001)  # Very small tau = nearly uniform

        A = np.random.randn(50, 10)
        energies = -np.arange(50, dtype=float)  # 0 to -49
        coefficients = np.random.randn(10)

        result = strategy.compress(A, energies, coefficients)

        # With very small tau, weights are nearly uniform
        # Energy should be close to the mean of [-49, -48, ..., 0] = -24.5
        assert -30 < result.energy < -20

    def test_rank_fraction_ignored(self):
        """rank_fraction parameter should be ignored."""
        strategy = DirectCompression()

        A = np.random.randn(50, 10)
        energies = np.random.randn(50)
        coefficients = np.random.randn(10)

        result1 = strategy.compress(A, energies, coefficients, rank_fraction=0.1)
        result2 = strategy.compress(A, energies, coefficients, rank_fraction=0.9)

        # Results should be identical
        assert result1.energy == result2.energy
        assert result1.rank == result2.rank
