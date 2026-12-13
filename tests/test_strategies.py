# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for compression strategies."""

import numpy as np
import pytest

from vqa_hgle.compression import CompressionResult
from vqa_hgle.linalg import _HAS_TORCH
from vqa_hgle.strategies import (
    CachedCompression,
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


class TestCachedCompression:
    """Tests for CachedCompression strategy."""

    def test_caches_svd(self):
        """Test that SVD is cached."""
        np.random.seed(42)
        strategy = CachedCompression()
        A = np.random.randn(50, 10)
        energies = np.random.randn(50)
        coefficients = np.random.randn(10)

        assert strategy.cache_size == 0

        strategy.compress(A, energies, coefficients, rank=5)

        assert strategy.cache_size == 1

    def test_reuses_cache(self):
        """Test that similar matrix reuses cache."""
        np.random.seed(42)
        strategy = CachedCompression(cache_threshold=0.2)
        A = np.random.randn(50, 10)
        energies = np.random.randn(50)
        coefficients = np.random.randn(10)

        strategy.compress(A, energies, coefficients, rank=5)
        initial_cache_size = strategy.cache_size

        A_similar = A + 0.01 * np.random.randn(50, 10)
        strategy.compress(A_similar, energies, coefficients, rank=5)

        assert strategy.cache_size == initial_cache_size

    def test_different_matrix_adds_to_cache(self):
        """Test that different matrix adds new cache entry."""
        np.random.seed(42)
        strategy = CachedCompression(cache_threshold=0.01)
        A1 = np.random.randn(50, 10)
        A2 = np.random.randn(50, 10)
        energies = np.random.randn(50)
        coefficients = np.random.randn(10)

        strategy.compress(A1, energies, coefficients, rank=5)
        strategy.compress(A2, energies, coefficients, rank=5)

        assert strategy.cache_size == 2

    def test_cache_eviction(self):
        """Test that old cache entries are evicted."""
        np.random.seed(42)
        strategy = CachedCompression(max_cache_size=2)
        energies = np.random.randn(50)
        coefficients = np.random.randn(10)

        for i in range(5):
            A = np.random.randn(50, 10) * (i + 1)
            strategy.compress(A, energies, coefficients, rank=5)

        assert strategy.cache_size == 2

    def test_clear_cache(self):
        """Test cache clearing."""
        np.random.seed(42)
        strategy = CachedCompression()
        A = np.random.randn(50, 10)
        energies = np.random.randn(50)
        coefficients = np.random.randn(10)

        strategy.compress(A, energies, coefficients, rank=5)
        assert strategy.cache_size == 1

        strategy.clear_cache()
        assert strategy.cache_size == 0

    def test_shape_mismatch_no_reuse(self):
        """Test that different shapes don't reuse cache."""
        np.random.seed(42)
        strategy = CachedCompression()

        A1 = np.random.randn(50, 10)
        A2 = np.random.randn(40, 10)
        energies1 = np.random.randn(50)
        energies2 = np.random.randn(40)
        coefficients = np.random.randn(10)

        strategy.compress(A1, energies1, coefficients, rank=5)
        strategy.compress(A2, energies2, coefficients, rank=5)

        assert strategy.cache_size == 2

    def test_empty_matrix(self):
        """Test handling of empty matrix."""
        strategy = CachedCompression()
        A = np.array([]).reshape(0, 0)
        energies = np.array([])
        coefficients = np.array([])

        result = strategy.compress(A, energies, coefficients)

        assert result.energy == 0.0
        assert result.rank == 0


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
