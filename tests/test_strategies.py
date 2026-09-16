"""Tests for compression strategies."""

import numpy as np
import pytest

from qiskit_addon_hgle.compression import CompressionResult
from qiskit_addon_hgle.linalg import _HAS_TORCH
from qiskit_addon_hgle.strategies import (
    CompressionStrategy,
    LeverageCompression,
)


class TestCompressionStrategyProtocol:
    """Tests for CompressionStrategy protocol."""

    def test_leverage_is_strategy(self):
        """Test that LeverageCompression implements protocol."""
        strategy = LeverageCompression()
        assert isinstance(strategy, CompressionStrategy)


class TestLeverageCompression:
    """Tests for LeverageCompression strategy."""

    def test_basic_compression(self):
        """Test basic compression works."""
        np.random.seed(42)
        strategy = LeverageCompression()
        A = np.random.randn(50, 10)
        energies = np.random.randn(50)
        coefficients = np.random.randn(10)

        result = strategy.compress(A, energies, coefficients, rank=5)

        assert isinstance(result, CompressionResult)
        assert result.rank == 5

    def test_uses_rank_fraction(self):
        """Test that rank_fraction is used when rank is None."""
        np.random.seed(42)
        strategy = LeverageCompression()
        A = np.random.randn(50, 20)
        energies = np.random.randn(50)
        coefficients = np.random.randn(20)

        result = strategy.compress(A, energies, coefficients, rank_fraction=0.25)

        assert result.rank == 5


class TestStrategiesWithBackends:
    """Tests to verify strategies work with different SVD backends."""

    @pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed")
    def test_leverage_compression_large_matrix(self):
        """Test LeverageCompression with large matrix (uses torch backend)."""
        np.random.seed(42)
        strategy = LeverageCompression()
        # Large matrix to trigger torch backend (>100k elements)
        A = np.random.randn(500, 300)
        energies = np.random.randn(500)
        coefficients = np.random.randn(300)

        result = strategy.compress(A, energies, coefficients, rank=20)

        assert isinstance(result, CompressionResult)
        assert result.rank == 20
        assert 0 <= result.kappa_r <= 1
        assert len(result.leverage_scores) == 500

    def test_strategies_deterministic(self):
        """Test that strategies produce deterministic results."""
        np.random.seed(42)
        A = np.random.randn(100, 50)
        energies = np.random.randn(100)
        coefficients = np.random.randn(50)

        strategy = LeverageCompression()

        result1 = strategy.compress(A, energies, coefficients, rank=10)
        result2 = strategy.compress(A, energies, coefficients, rank=10)

        assert result1.energy == result2.energy
        assert result1.kappa_r == result2.kappa_r
        assert np.allclose(result1.leverage_scores, result2.leverage_scores)
