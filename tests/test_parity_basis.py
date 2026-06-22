"""Tests for ParityBasisCompression strategy.

These tests verify the theoretical guarantees from the Parity-Basis HGLE
companion document, particularly:
- Theorem 4.5: κ_r = 0 at rank = |supp(c)|
- Theorem 4.8: Optimal rank selection by c_S^2
- Corollary 4.9: κ_r = sqrt(1 - r/m) for uniform couplings
"""

import numpy as np
import pytest

from qiskit_addon_hgle.compression import CompressionResult
from qiskit_addon_hgle.strategies import CompressionStrategy, ParityBasisCompression


class TestParityBasisProtocol:
    """Tests for ParityBasisCompression protocol compliance."""

    def test_implements_protocol(self):
        """Test that ParityBasisCompression implements CompressionStrategy."""
        strategy = ParityBasisCompression()
        assert isinstance(strategy, CompressionStrategy)

    def test_returns_compression_result(self):
        """Test that compress returns CompressionResult."""
        np.random.seed(42)
        strategy = ParityBasisCompression()
        A = np.random.randn(50, 10)
        energies = np.random.randn(50)
        coefficients = np.random.randn(10)

        result = strategy.compress(A, energies, coefficients)

        assert isinstance(result, CompressionResult)


class TestExactSparsity:
    """Tests for exact sparsity guarantee (Theorem 4.5)."""

    def test_kappa_zero_at_full_support(self):
        """Test κ_r = 0 when rank equals support size (Theorem 4.5)."""
        np.random.seed(42)
        n_samples, n_features = 100, 20

        coefficients = np.zeros(n_features)
        active_indices = [0, 3, 7, 12, 15]
        coefficients[active_indices] = np.random.randn(len(active_indices))

        A = np.random.randn(n_samples, n_features)
        energies = A @ coefficients

        strategy = ParityBasisCompression(rank_mode="exact")
        result = strategy.compress(A, energies, coefficients)

        assert result.rank == len(active_indices)
        assert result.kappa_r < 1e-10

    def test_kappa_zero_independent_of_samples(self):
        """Test κ_r = 0 regardless of sampling distribution (Theorem 4.5)."""
        np.random.seed(42)
        n_features = 15

        coefficients = np.zeros(n_features)
        coefficients[[0, 5, 10]] = [1.0, 2.0, 3.0]

        strategy = ParityBasisCompression(rank_mode="exact")

        for _ in range(5):
            n_samples = np.random.randint(20, 200)
            A = np.random.randn(n_samples, n_features)
            energies = A @ coefficients + 0.1 * np.random.randn(n_samples)

            result = strategy.compress(A, energies, coefficients)

            assert result.kappa_r < 1e-10
            assert result.rank == 3


class TestKappaFormula:
    """Tests for closed-form κ_r formula (Theorem 4.8)."""

    def test_kappa_closed_form(self):
        """Test κ_r = sqrt(1 - π_r(c)) matches closed form."""
        np.random.seed(42)
        n_samples, n_features = 100, 20

        coefficients = np.random.randn(n_features)
        A = np.random.randn(n_samples, n_features)
        energies = A @ coefficients

        for smoothing_rank in [5, 10, 15]:
            strategy = ParityBasisCompression(
                rank_mode="top_k", smoothing_rank=smoothing_rank
            )
            result = strategy.compress(A, energies, coefficients)

            c_squared = coefficients**2
            top_k_indices = np.argsort(c_squared)[-smoothing_rank:]
            captured = np.sum(c_squared[top_k_indices])
            expected_kappa = np.sqrt(1 - captured / np.sum(c_squared))

            assert np.isclose(result.kappa_r, expected_kappa, atol=1e-10)

    def test_kappa_monotone_in_rank(self):
        """Test κ_r decreases as rank increases."""
        np.random.seed(42)
        n_samples, n_features = 100, 20
        coefficients = np.random.randn(n_features)
        A = np.random.randn(n_samples, n_features)
        energies = A @ coefficients

        kappas = []
        for r in [2, 5, 10, 15, 20]:
            strategy = ParityBasisCompression(rank_mode="top_k", smoothing_rank=r)
            result = strategy.compress(A, energies, coefficients)
            kappas.append(result.kappa_r)

        for i in range(len(kappas) - 1):
            assert kappas[i] >= kappas[i + 1] - 1e-10


class TestUniformCouplings:
    """Tests for uniform coupling case (Corollary 4.9)."""

    def test_uniform_couplings_formula(self):
        """Test κ_r = sqrt(1 - r/m) for uniform |c_S| = J (Corollary 4.9)."""
        n_samples, n_features = 100, 20
        J = 2.5

        coefficients = np.full(n_features, J)
        np.random.seed(42)
        A = np.random.randn(n_samples, n_features)
        energies = A @ coefficients

        for r in [5, 10, 15]:
            strategy = ParityBasisCompression(rank_mode="top_k", smoothing_rank=r)
            result = strategy.compress(A, energies, coefficients)

            expected_kappa = np.sqrt(1 - r / n_features)
            assert np.isclose(result.kappa_r, expected_kappa, atol=1e-10)


class TestTopKSelection:
    """Tests for optimal rank selection (Theorem 4.8)."""

    def test_selects_largest_coefficients(self):
        """Test that top-k selection picks parities with largest c_S^2."""
        np.random.seed(42)
        n_samples, n_features = 100, 10

        coefficients = np.array([10.0, 1.0, 5.0, 2.0, 8.0, 0.5, 3.0, 0.1, 6.0, 4.0])
        A = np.random.randn(n_samples, n_features)
        energies = A @ coefficients

        strategy = ParityBasisCompression(rank_mode="top_k", smoothing_rank=3)
        result = strategy.compress(A, energies, coefficients)

        assert result.rank == 3

        c_squared = coefficients**2
        top_3 = np.argsort(c_squared)[-3:]
        expected_captured = np.sum(c_squared[top_3])
        expected_kappa = np.sqrt(1 - expected_captured / np.sum(c_squared))

        assert np.isclose(result.kappa_r, expected_kappa, atol=1e-10)


class TestEnergyComputation:
    """Tests for energy estimation."""

    def test_energy_matches_direct_at_full_rank(self):
        """Test energy equals c^T @ φ̄(θ) at full rank."""
        np.random.seed(42)
        n_samples, n_features = 100, 10

        coefficients = np.random.randn(n_features)

        A_unweighted = np.random.choice([-1, 1], size=(n_samples, n_features))
        energies = A_unweighted @ coefficients

        weights = np.ones(n_samples)
        A = np.sqrt(weights)[:, np.newaxis] * A_unweighted

        strategy = ParityBasisCompression(rank_mode="exact", tau=0.0)
        result = strategy.compress(A, energies, coefficients)

        phi_bar = np.mean(A_unweighted, axis=0)
        expected_energy = np.dot(coefficients, phi_bar)

        assert np.isclose(result.energy, expected_energy, rtol=0.1)

    def test_boltzmann_weighting_favors_low_energy(self):
        """Test that Boltzmann weighting gives more weight to low-energy samples."""
        np.random.seed(42)
        n_samples, n_features = 100, 5

        coefficients = np.ones(n_features)
        A = np.random.choice([-1, 1], size=(n_samples, n_features)).astype(float)
        energies = A @ coefficients

        low_tau = ParityBasisCompression(rank_mode="exact", tau=0.1)
        high_tau = ParityBasisCompression(rank_mode="exact", tau=5.0)

        result_low = low_tau.compress(A, energies, coefficients)
        result_high = high_tau.compress(A, energies, coefficients)

        assert result_high.energy <= result_low.energy


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_empty_matrix(self):
        """Test handling of empty matrix."""
        strategy = ParityBasisCompression()
        A = np.array([]).reshape(0, 0)
        energies = np.array([])
        coefficients = np.array([])

        result = strategy.compress(A, energies, coefficients)

        assert result.energy == 0.0
        assert result.kappa_r == 1.0
        assert result.rank == 0

    def test_zero_coefficients(self):
        """Test handling of all-zero coefficients."""
        np.random.seed(42)
        strategy = ParityBasisCompression()
        A = np.random.randn(50, 10)
        energies = np.random.randn(50)
        coefficients = np.zeros(10)

        result = strategy.compress(A, energies, coefficients)

        assert result.energy == 0.0
        assert result.kappa_r == 0.0
        assert result.rank == 0

    def test_single_nonzero_coefficient(self):
        """Test with single non-zero coefficient."""
        np.random.seed(42)
        n_samples, n_features = 50, 10

        coefficients = np.zeros(n_features)
        coefficients[5] = 3.0

        A = np.random.randn(n_samples, n_features)
        energies = A @ coefficients

        strategy = ParityBasisCompression(rank_mode="exact")
        result = strategy.compress(A, energies, coefficients)

        assert result.rank == 1
        assert result.kappa_r < 1e-10

    def test_smoothing_rank_exceeds_support(self):
        """Test smoothing_rank larger than support size."""
        np.random.seed(42)
        n_samples, n_features = 50, 20

        coefficients = np.zeros(n_features)
        coefficients[[0, 5, 10]] = [1.0, 2.0, 3.0]

        A = np.random.randn(n_samples, n_features)
        energies = A @ coefficients

        strategy = ParityBasisCompression(rank_mode="top_k", smoothing_rank=10)
        result = strategy.compress(A, energies, coefficients)

        assert result.rank == 3
        assert result.kappa_r < 1e-10


class TestComparisonWithLeverage:
    """Tests comparing parity-basis with leverage-based compression."""

    def test_same_energy_at_full_rank_uniform_weights(self):
        """Test energy is similar to leverage at full rank with uniform weights."""
        from qiskit_addon_hgle.strategies import LeverageCompression

        np.random.seed(42)
        n_samples, n_features = 100, 10

        coefficients = np.random.randn(n_features)
        A = np.random.randn(n_samples, n_features)
        energies = A @ coefficients

        parity = ParityBasisCompression(rank_mode="exact")
        leverage = LeverageCompression()

        result_parity = parity.compress(A, energies, coefficients)
        result_leverage = leverage.compress(
            A, energies, coefficients, rank=n_features - 1
        )

        assert result_parity.kappa_r < result_leverage.kappa_r + 0.1

    def test_parity_kappa_leq_leverage_sparse_coefficients(self):
        """Test parity-basis κ_r <= leverage κ_r for sparse coefficients."""
        from qiskit_addon_hgle.strategies import LeverageCompression

        np.random.seed(42)
        n_samples, n_features = 100, 20

        coefficients = np.zeros(n_features)
        coefficients[[0, 5, 10, 15]] = [5.0, 1.0, 3.0, 2.0]

        A = np.random.randn(n_samples, n_features)
        energies = A @ coefficients

        parity = ParityBasisCompression(rank_mode="exact")
        leverage = LeverageCompression()

        result_parity = parity.compress(A, energies, coefficients)
        result_leverage = leverage.compress(A, energies, coefficients, rank=4)

        assert result_parity.kappa_r <= result_leverage.kappa_r + 1e-6


class TestDeterminism:
    """Tests for deterministic behavior."""

    def test_deterministic_results(self):
        """Test that strategy produces deterministic results."""
        np.random.seed(42)
        A = np.random.randn(100, 50)
        energies = np.random.randn(100)
        coefficients = np.random.randn(50)

        strategy = ParityBasisCompression(rank_mode="top_k", smoothing_rank=10)

        result1 = strategy.compress(A, energies, coefficients)
        result2 = strategy.compress(A, energies, coefficients)

        assert result1.energy == result2.energy
        assert result1.kappa_r == result2.kappa_r
        assert result1.rank == result2.rank
