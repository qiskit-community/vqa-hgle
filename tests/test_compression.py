# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for compression module."""

import dataclasses

import numpy as np
import pytest

from vqa_hgle.compression import (
    CompressionResult,
    compress_feature_matrix,
    compute_effective_rank,
    compute_kappa_r,
    compute_leverage_scores,
    hgle_energy_estimate,
)


class TestCompressionResult:
    """Tests for CompressionResult dataclass."""

    def test_creation(self):
        """Test creating a CompressionResult."""
        result = CompressionResult(
            energy=1.5,
            kappa_r=0.1,
            rank=5,
            singular_values=np.array([1.0, 0.5, 0.2]),
            leverage_scores=np.array([0.3, 0.4, 0.3]),
        )
        assert result.energy == 1.5
        assert result.kappa_r == 0.1
        assert result.rank == 5
        assert len(result.singular_values) == 3
        assert len(result.leverage_scores) == 3

    def test_frozen(self):
        """Test that CompressionResult is immutable."""
        result = CompressionResult(
            energy=1.5,
            kappa_r=0.1,
            rank=5,
            singular_values=np.array([1.0]),
            leverage_scores=np.array([1.0]),
        )
        with pytest.raises(dataclasses.FrozenInstanceError):
            result.energy = 2.0


class TestCompressFeatureMatrix:
    """Tests for compress_feature_matrix function."""

    def test_basic_compression(self):
        """Test basic compression works."""
        np.random.seed(42)
        A = np.random.randn(100, 10)
        energies = np.random.randn(100)
        coefficients = np.random.randn(10)

        result = compress_feature_matrix(A, energies, coefficients, rank=5)

        assert isinstance(result, CompressionResult)
        assert result.rank == 5
        assert 0 <= result.kappa_r <= 1
        assert len(result.singular_values) == 10
        assert len(result.leverage_scores) == 100

    def test_rank_fraction(self):
        """Test rank is computed from fraction when not specified."""
        np.random.seed(42)
        A = np.random.randn(100, 20)
        energies = np.random.randn(100)
        coefficients = np.random.randn(20)

        result = compress_feature_matrix(A, energies, coefficients, rank_fraction=0.25)

        assert result.rank == 5

    def test_rank_capped_by_dimensions(self):
        """Test rank is capped by matrix dimensions."""
        np.random.seed(42)
        A = np.random.randn(5, 10)
        energies = np.random.randn(5)
        coefficients = np.random.randn(10)

        result = compress_feature_matrix(A, energies, coefficients, rank=100)

        assert result.rank <= min(5, 10) - 1

    def test_empty_matrix(self):
        """Test handling of empty matrix."""
        A = np.array([]).reshape(0, 0)
        energies = np.array([])
        coefficients = np.array([])

        result = compress_feature_matrix(A, energies, coefficients)

        assert result.energy == 0.0
        assert result.kappa_r == 1.0
        assert result.rank == 0

    def test_leverage_scores_sum(self):
        """Test leverage scores sum to rank."""
        np.random.seed(42)
        A = np.random.randn(100, 10)
        energies = np.random.randn(100)
        coefficients = np.random.randn(10)

        result = compress_feature_matrix(A, energies, coefficients, rank=5)

        assert np.isclose(np.sum(result.leverage_scores), 5, rtol=1e-5)

    def test_energy_is_weighted_average(self):
        """Test that energy is a weighted average of energies."""
        np.random.seed(42)
        A = np.random.randn(10, 5)
        energies = np.array([1.0] * 10)
        coefficients = np.random.randn(5)

        result = compress_feature_matrix(A, energies, coefficients, rank=3)

        assert np.isclose(result.energy, 1.0, rtol=1e-5)

    def test_kappa_r_decreases_with_rank(self):
        """Test that kappa_r generally decreases as rank increases."""
        np.random.seed(42)
        A = np.random.randn(100, 20)
        energies = np.random.randn(100)
        coefficients = np.random.randn(20)

        kappas = []
        for rank in [2, 5, 10, 15]:
            result = compress_feature_matrix(A, energies, coefficients, rank=rank)
            kappas.append(result.kappa_r)

        assert kappas[-1] <= kappas[0]


class TestComputeLeverageScores:
    """Tests for compute_leverage_scores function."""

    def test_basic_computation(self):
        """Test basic leverage score computation."""
        np.random.seed(42)
        A = np.random.randn(50, 10)

        scores = compute_leverage_scores(A, rank=5)

        assert len(scores) == 50
        assert np.all(scores >= 0)
        assert np.isclose(np.sum(scores), 5, rtol=1e-5)

    def test_full_rank(self):
        """Test with full rank."""
        np.random.seed(42)
        A = np.random.randn(10, 5)

        scores = compute_leverage_scores(A)

        assert np.isclose(np.sum(scores), 5, rtol=1e-5)

    def test_empty_matrix(self):
        """Test with empty matrix."""
        A = np.array([]).reshape(0, 5)

        scores = compute_leverage_scores(A)

        assert len(scores) == 0


class TestComputeEffectiveRank:
    """Tests for compute_effective_rank function (participation ratio)."""

    def test_rank_one_matrix(self):
        """Test effective rank of rank-1 matrix."""
        v = np.random.randn(10)
        A = np.outer(v, v)

        eff_rank = compute_effective_rank(A)

        assert eff_rank < 2

    def test_empty_matrix(self):
        """Test effective rank of empty matrix."""
        A = np.array([]).reshape(0, 5)

        eff_rank = compute_effective_rank(A)

        assert eff_rank == 0.0

    def test_effective_rank_bounds(self):
        """Test effective rank is bounded by actual rank."""
        np.random.seed(42)
        A = np.random.randn(20, 10)

        eff_rank = compute_effective_rank(A)

        assert 0 < eff_rank <= 10

    def test_participation_ratio_formula(self):
        """Test participation ratio: (Σσ²)² / Σσ⁴."""
        np.random.seed(42)
        A = np.random.randn(30, 10)
        _, S, _ = np.linalg.svd(A, full_matrices=False)

        sv_squared = S**2
        total_var = np.sum(sv_squared)
        expected = total_var**2 / np.sum(sv_squared**2)

        eff_rank = compute_effective_rank(A)

        assert np.isclose(eff_rank, expected, rtol=1e-5)


class TestComputeKappaR:
    """Tests for compute_kappa_r function."""

    def test_zero_residual(self):
        """Test κ_r is 0 when c is in subspace."""
        np.random.seed(42)
        V_r = np.eye(5, 3)
        coefficients = V_r @ np.random.randn(3)

        kappa = compute_kappa_r(coefficients, V_r)

        assert np.isclose(kappa, 0.0, atol=1e-10)

    def test_full_residual(self):
        """Test κ_r approaches 1 when c is orthogonal to subspace."""
        V_r = np.array([[1, 0], [0, 1], [0, 0], [0, 0], [0, 0]])
        coefficients = np.array([0, 0, 1, 0, 0])

        kappa = compute_kappa_r(coefficients, V_r)

        assert np.isclose(kappa, 1.0, rtol=1e-5)

    def test_partial_residual(self):
        """Test κ_r is between 0 and 1 for partial overlap."""
        np.random.seed(42)
        V_r = np.linalg.qr(np.random.randn(10, 3))[0]
        coefficients = np.random.randn(10)

        kappa = compute_kappa_r(coefficients, V_r)

        assert 0 < kappa < 1

    def test_zero_coefficients(self):
        """Test κ_r is 0 for zero coefficients."""
        V_r = np.eye(5, 3)
        coefficients = np.zeros(5)

        kappa = compute_kappa_r(coefficients, V_r)

        assert kappa == 0.0


class TestHGLEEnergyEstimate:
    """Tests for hgle_energy_estimate function (full HGLE algorithm)."""

    def test_basic_estimate(self):
        """Test basic HGLE energy estimate."""
        np.random.seed(42)
        A = np.random.randn(100, 10)
        energies = np.random.randn(100)
        weights = np.ones(100) / 100
        coefficients = np.random.randn(10)

        energy, leverage, basis = hgle_energy_estimate(
            A, energies, weights, coefficients, rank=5, seed=42
        )

        assert isinstance(energy, float)
        assert len(leverage) == 100
        assert basis.shape[1] <= 5

    def test_deterministic_with_seed(self):
        """Test HGLE estimate is deterministic with seed."""
        np.random.seed(42)
        A = np.random.randn(100, 10)
        energies = np.random.randn(100)
        weights = np.ones(100) / 100
        coefficients = np.random.randn(10)

        e1, _, _ = hgle_energy_estimate(A, energies, weights, coefficients, rank=5, seed=123)
        e2, _, _ = hgle_energy_estimate(A, energies, weights, coefficients, rank=5, seed=123)

        assert e1 == e2

    def test_leverage_scores_non_negative(self):
        """Test leverage scores are non-negative."""
        np.random.seed(42)
        A = np.random.randn(50, 10)
        energies = np.random.randn(50)
        weights = np.ones(50) / 50
        coefficients = np.random.randn(10)

        _, leverage, _ = hgle_energy_estimate(A, energies, weights, coefficients, rank=5, seed=42)

        assert np.all(leverage >= 0)

    def test_reduced_basis_orthonormal(self):
        """Test reduced basis columns are orthonormal."""
        np.random.seed(42)
        A = np.random.randn(100, 10)
        energies = np.random.randn(100)
        weights = np.ones(100) / 100
        coefficients = np.random.randn(10)

        _, _, basis = hgle_energy_estimate(A, energies, weights, coefficients, rank=5, seed=42)

        gram = basis.T @ basis
        assert np.allclose(gram, np.eye(gram.shape[0]), atol=1e-10)
