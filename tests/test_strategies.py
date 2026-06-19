"""Tests for compression strategies."""

import numpy as np
import pytest

from qiskit_addon_hgle.compression import CompressionResult
from qiskit_addon_hgle.linalg import _HAS_TORCH
from qiskit_addon_hgle.strategies import (
    AdaptiveRankCompression,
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

    def test_adaptive_is_strategy(self):
        """Test that AdaptiveRankCompression implements protocol."""
        strategy = AdaptiveRankCompression()
        assert isinstance(strategy, CompressionStrategy)

    def test_cached_is_strategy(self):
        """Test that CachedCompression implements protocol."""
        strategy = CachedCompression()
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


class TestAdaptiveRankCompression:
    """Tests for AdaptiveRankCompression strategy."""

    def test_finds_minimum_rank(self):
        """Test that adaptive rank finds minimum sufficient rank."""
        np.random.seed(42)
        strategy = AdaptiveRankCompression(kappa_threshold=0.5)

        v = np.random.randn(10)
        A = np.outer(np.random.randn(50), v)
        A += 0.1 * np.random.randn(50, 10)
        energies = np.random.randn(50)
        coefficients = np.random.randn(10)

        result = strategy.compress(A, energies, coefficients)

        assert result.kappa_r <= 0.5 or result.rank == strategy.max_rank

    def test_respects_min_rank(self):
        """Test that min_rank is respected."""
        np.random.seed(42)
        strategy = AdaptiveRankCompression(min_rank=5)
        A = np.random.randn(50, 10)
        energies = np.random.randn(50)
        coefficients = np.random.randn(10)

        result = strategy.compress(A, energies, coefficients)

        assert result.rank >= 5

    def test_respects_max_rank(self):
        """Test that max_rank is respected."""
        np.random.seed(42)
        strategy = AdaptiveRankCompression(max_rank=3, kappa_threshold=0.001)
        A = np.random.randn(50, 10)
        energies = np.random.randn(50)
        coefficients = np.random.randn(10)

        result = strategy.compress(A, energies, coefficients)

        assert result.rank <= 3

    def test_empty_matrix(self):
        """Test handling of empty matrix."""
        strategy = AdaptiveRankCompression()
        A = np.array([]).reshape(0, 0)
        energies = np.array([])
        coefficients = np.array([])

        result = strategy.compress(A, energies, coefficients)

        assert result.energy == 0.0
        assert result.rank == 0

    def test_zero_coefficients(self):
        """Test handling of zero coefficients."""
        np.random.seed(42)
        strategy = AdaptiveRankCompression()
        A = np.random.randn(50, 10)
        energies = np.random.randn(50)
        coefficients = np.zeros(10)

        result = strategy.compress(A, energies, coefficients)

        assert result.kappa_r == 0.0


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

    @pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed")
    def test_adaptive_rank_large_matrix(self):
        """Test AdaptiveRankCompression with large matrix (uses torch backend)."""
        np.random.seed(42)
        strategy = AdaptiveRankCompression(kappa_threshold=0.3, max_rank=30)
        # Large matrix to trigger torch backend
        A = np.random.randn(500, 300)
        energies = np.random.randn(500)
        coefficients = np.random.randn(300)

        result = strategy.compress(A, energies, coefficients)

        assert isinstance(result, CompressionResult)
        assert result.rank >= strategy.min_rank
        assert result.rank <= strategy.max_rank

    @pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed")
    def test_cached_compression_large_matrix(self):
        """Test CachedCompression with large matrix (uses torch backend)."""
        np.random.seed(42)
        strategy = CachedCompression()
        # Large matrix to trigger torch backend
        A = np.random.randn(500, 300)
        energies = np.random.randn(500)
        coefficients = np.random.randn(300)

        result = strategy.compress(A, energies, coefficients, rank=20)

        assert isinstance(result, CompressionResult)
        assert result.rank == 20
        assert strategy.cache_size == 1

    def test_strategies_results_consistent(self):
        """Test that all strategies produce consistent results on same input."""
        np.random.seed(42)
        A = np.random.randn(100, 50)
        energies = np.random.randn(100)
        coefficients = np.random.randn(50)
        rank = 10

        leverage = LeverageCompression()
        cached = CachedCompression()

        result_leverage = leverage.compress(A, energies, coefficients, rank=rank)
        result_cached = cached.compress(A, energies, coefficients, rank=rank)

        # Both should produce same results (same algorithm, same input)
        assert np.isclose(result_leverage.energy, result_cached.energy)
        assert np.isclose(result_leverage.kappa_r, result_cached.kappa_r)
        assert result_leverage.rank == result_cached.rank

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
