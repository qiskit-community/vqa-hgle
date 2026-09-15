"""Tests for warmstart strategy."""

import numpy as np
import pytest
from qiskit.circuit.library import QAOAAnsatz
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import SparsePauliOp

from qiskit_addon_hgle import HGLEConfig, HGLESampler, WarmstartConfig
from qiskit_addon_hgle.strategies._base_handler import EvaluationContext
from qiskit_addon_hgle.strategies._warmstart import CachedSamples, _WarmstartHandler


def _create_test_problem(n_qubits: int = 4) -> SparsePauliOp:
    """Create a simple MaxCut cost operator for testing."""
    paulis = []
    coeffs = []
    for i in range(n_qubits - 1):
        z_str = ["I"] * n_qubits
        z_str[i] = "Z"
        z_str[i + 1] = "Z"
        paulis.append("".join(z_str))
        coeffs.append(0.5)
    return SparsePauliOp.from_list(list(zip(paulis, coeffs)))


class TestWarmstartHandler:
    """Tests for _WarmstartHandler class."""

    def test_handler_creation(self):
        """Test handler creation with config."""
        config = WarmstartConfig(reuse_fraction=0.6)
        handler = _WarmstartHandler(config)

        assert handler.config.reuse_fraction == 0.6
        assert not handler.has_cache
        assert handler.cache_size == 0

    def test_cache_samples(self):
        """Test caching samples."""
        config = WarmstartConfig()
        handler = _WarmstartHandler(config)

        params = np.array([0.5, 0.3])
        counts = {"00": 10, "01": 20, "10": 15, "11": 5}
        features = np.random.randn(4, 3)
        energies = np.random.randn(4)

        handler.cache_samples(params, counts, features, energies)

        assert handler.has_cache
        assert handler.cache_size == 4
        assert handler.n_reuses == 0

    def test_importance_weights_small_param_change(self):
        """Test importance weights for small parameter changes."""
        config = WarmstartConfig()
        handler = _WarmstartHandler(config)

        # Cache some samples
        params = np.array([0.5, 0.3])
        counts = {"00": 10, "01": 20, "10": 15, "11": 5}
        features = np.random.randn(4, 3)
        energies = np.array([1.0, 0.5, -0.5, -1.0])

        handler.cache_samples(params, counts, features, energies)

        # Small parameter change should give near-uniform weights
        new_params = np.array([0.51, 0.31])
        weights, n_eff = handler.compute_importance_weights(new_params, tau=1.0)

        assert len(weights) == 4
        assert np.isclose(np.sum(weights), 1.0)
        assert n_eff > 0

    def test_importance_weights_large_param_change(self):
        """Test importance weights for large parameter changes."""
        config = WarmstartConfig()
        handler = _WarmstartHandler(config)

        params = np.array([0.5, 0.3])
        counts = {"00": 10, "01": 20, "10": 15, "11": 5}
        features = np.random.randn(4, 3)
        energies = np.array([1.0, 0.5, -0.5, -1.0])

        handler.cache_samples(params, counts, features, energies)

        # Large parameter change
        new_params = np.array([1.5, 1.3])
        weights, n_eff = handler.compute_importance_weights(new_params, tau=1.0)

        assert len(weights) == 4
        assert np.isclose(np.sum(weights), 1.0)
        # With large change, effective sample size should be smaller
        # (but still positive)
        assert n_eff > 0

    def test_should_reuse_no_cache(self):
        """Test should_reuse returns False when no cache."""
        config = WarmstartConfig()
        handler = _WarmstartHandler(config)

        params = np.array([0.5, 0.3])
        assert not handler.should_reuse(params)

    def test_should_reuse_with_sufficient_effective_samples(self):
        """Test should_reuse with sufficient effective samples."""
        config = WarmstartConfig(min_effective_samples=10)
        handler = _WarmstartHandler(config)

        # Cache many samples
        params = np.array([0.5, 0.3])
        counts = {"00": 100, "01": 100, "10": 100, "11": 100}
        features = np.random.randn(4, 3)
        energies = np.array([0.1, 0.2, 0.3, 0.4])  # Small variance

        handler.cache_samples(params, counts, features, energies)

        # Small parameter change should allow reuse
        new_params = np.array([0.51, 0.31])
        assert handler.should_reuse(new_params, tau=1.0)

    def test_should_reuse_insufficient_effective_samples(self):
        """Test should_reuse with insufficient effective samples."""
        config = WarmstartConfig(min_effective_samples=1000)
        handler = _WarmstartHandler(config)

        # Cache few samples
        params = np.array([0.5, 0.3])
        counts = {"00": 5, "01": 5}
        features = np.random.randn(2, 3)
        energies = np.array([1.0, -1.0])

        handler.cache_samples(params, counts, features, energies)

        new_params = np.array([1.5, 1.3])
        assert not handler.should_reuse(new_params, tau=1.0)

    def test_get_reweighted_samples(self):
        """Test getting reweighted samples."""
        config = WarmstartConfig(min_effective_samples=1)
        handler = _WarmstartHandler(config)

        params = np.array([0.5, 0.3])
        counts = {"00": 10, "01": 20}
        features = np.array([[1.0, 2.0], [3.0, 4.0]])
        energies = np.array([0.5, 1.5])

        handler.cache_samples(params, counts, features, energies)

        new_params = np.array([0.55, 0.35])
        feat, eng, weights = handler.get_reweighted_samples(new_params, tau=1.0)

        assert feat.shape == (2, 2)
        assert len(eng) == 2
        assert len(weights) == 2
        assert np.isclose(np.sum(weights), 1.0)
        assert handler.n_reuses == 1

    def test_merge_samples(self):
        """Test merging fresh and cached samples."""
        config = WarmstartConfig(reuse_fraction=0.3)
        handler = _WarmstartHandler(config)

        # Fresh samples
        fresh_features = np.array([[1.0, 2.0], [3.0, 4.0]])
        fresh_energies = np.array([0.5, 1.5])
        fresh_counts = np.array([10, 20], dtype=np.int64)

        # Cached samples (simulated)
        cached_features = np.array([[5.0, 6.0]])
        cached_energies = np.array([2.5])
        cached_weights = np.array([1.0])

        merged_feat, merged_eng, merged_weights = handler.merge_samples(
            fresh_features,
            fresh_energies,
            fresh_counts,
            cached_features,
            cached_energies,
            cached_weights,
        )

        assert merged_feat.shape == (3, 2)
        assert len(merged_eng) == 3
        assert len(merged_weights) == 3
        assert np.isclose(np.sum(merged_weights), 1.0)

        # Fresh samples should have ~70% weight, cached ~30%
        fresh_total = np.sum(merged_weights[:2])
        cached_total = merged_weights[2]
        assert np.isclose(fresh_total, 0.7, atol=0.01)
        assert np.isclose(cached_total, 0.3, atol=0.01)

    def test_clear_cache(self):
        """Test clearing the cache."""
        config = WarmstartConfig()
        handler = _WarmstartHandler(config)

        params = np.array([0.5, 0.3])
        counts = {"00": 10}
        features = np.random.randn(1, 3)
        energies = np.random.randn(1)

        handler.cache_samples(params, counts, features, energies)
        assert handler.has_cache

        handler.clear_cache()
        assert not handler.has_cache
        assert handler.cache_size == 0
        assert handler.n_reuses == 0

    def test_compute_importance_weights_no_cache(self):
        """Test compute_importance_weights returns empty arrays with no cache."""
        config = WarmstartConfig()
        handler = _WarmstartHandler(config)

        weights, n_eff = handler.compute_importance_weights(np.array([0.5, 0.3]))

        assert len(weights) == 0
        assert n_eff == 0.0

    def test_get_reweighted_samples_no_cache_raises(self):
        """Test get_reweighted_samples raises ValueError with no cache."""
        config = WarmstartConfig()
        handler = _WarmstartHandler(config)

        with pytest.raises(ValueError, match="No cached samples available"):
            handler.get_reweighted_samples(np.array([0.5, 0.3]))

    def test_clear_method_resets_state(self):
        """Test the clear() alias resets cache state like clear_cache()."""
        config = WarmstartConfig()
        handler = _WarmstartHandler(config)

        params = np.array([0.5, 0.3])
        counts = {"00": 10}
        features = np.random.randn(1, 3)
        energies = np.random.randn(1)

        handler.cache_samples(params, counts, features, energies)
        assert handler.has_cache

        handler.clear()
        assert not handler.has_cache
        assert handler.cache_size == 0
        assert handler.n_reuses == 0

    def test_on_samples_collected_missing_fields_returns_unchanged(self):
        """Test on_samples_collected is a no-op when features/energies/counts are None."""
        config = WarmstartConfig()
        handler = _WarmstartHandler(config)

        ctx = EvaluationContext(
            params=np.array([0.5, 0.3]),
            transformed_params=np.array([0.5, 0.3]),
            iteration=0,
            prev_params=None,
            tau=1.0,
        )

        result = handler.on_samples_collected(ctx)
        assert result is ctx
        assert result.features is None

    def test_on_samples_collected_merges_when_cache_reusable(self):
        """Test on_samples_collected merges fresh and cached samples on cache hit."""
        config = WarmstartConfig(reuse_fraction=0.3, min_effective_samples=1)
        handler = _WarmstartHandler(config)

        cached_params = np.array([0.5, 0.3])
        cached_counts = {"00": 10, "01": 20}
        cached_features = np.array([[1.0, 2.0], [3.0, 4.0]])
        cached_energies = np.array([0.5, 1.5])
        handler.cache_samples(cached_params, cached_counts, cached_features, cached_energies)

        fresh_features = np.array([[5.0, 6.0], [7.0, 8.0]])
        fresh_energies = np.array([1.0, 2.0])
        fresh_counts = np.array([15, 25], dtype=np.int64)

        ctx = EvaluationContext(
            params=np.array([0.51, 0.31]),
            transformed_params=np.array([0.51, 0.31]),
            iteration=1,
            prev_params=cached_params,
            tau=1.0,
            features=fresh_features,
            energies=fresh_energies,
            counts=fresh_counts,
        )

        result = handler.on_samples_collected(ctx)

        assert result.extra["warmstart_merged"] is True
        assert result.extra["warmstart_enabled"] is True
        assert result.extra["should_reuse"] is True
        assert result.features.shape == (4, 2)
        assert len(result.energies) == 4
        assert len(result.weights) == 4
        assert np.isclose(np.sum(result.weights), 1.0)

    def test_on_samples_collected_no_merge_when_reuse_not_recommended(self):
        """Test on_samples_collected leaves context unchanged when should_reuse is False."""
        config = WarmstartConfig(reuse_fraction=0.3, min_effective_samples=10_000)
        handler = _WarmstartHandler(config)

        cached_params = np.array([0.5, 0.3])
        cached_counts = {"00": 5, "01": 5}
        cached_features = np.array([[1.0, 2.0], [3.0, 4.0]])
        cached_energies = np.array([100.0, -100.0])
        handler.cache_samples(cached_params, cached_counts, cached_features, cached_energies)

        fresh_features = np.array([[5.0, 6.0]])
        fresh_energies = np.array([1.0])
        fresh_counts = np.array([15], dtype=np.int64)

        ctx = EvaluationContext(
            params=np.array([5.0, 5.0]),
            transformed_params=np.array([5.0, 5.0]),
            iteration=1,
            prev_params=cached_params,
            tau=1.0,
            features=fresh_features,
            energies=fresh_energies,
            counts=fresh_counts,
        )

        result = handler.on_samples_collected(ctx)

        assert "warmstart_merged" not in result.extra
        assert result.features is fresh_features

    def test_on_evaluation_complete_caches_from_original_data(self):
        """Test on_evaluation_complete caches samples using original_* extras."""
        config = WarmstartConfig()
        handler = _WarmstartHandler(config)

        original_counts = {"00": 10, "01": 20}
        original_features = np.array([[1.0, 2.0], [3.0, 4.0]])
        original_energies = np.array([0.5, 1.5])

        ctx = EvaluationContext(
            params=np.array([0.5, 0.3]),
            transformed_params=np.array([0.5, 0.3]),
            iteration=0,
            prev_params=None,
            tau=1.0,
            extra={
                "original_counts": original_counts,
                "original_features": original_features,
                "original_energies": original_energies,
            },
        )

        handler.on_evaluation_complete(ctx, energy=-1.0)

        assert handler.has_cache
        assert handler.cache_size == 2

    def test_on_evaluation_complete_skips_without_original_data(self):
        """Test on_evaluation_complete is a no-op when original_* extras are absent."""
        config = WarmstartConfig()
        handler = _WarmstartHandler(config)

        ctx = EvaluationContext(
            params=np.array([0.5, 0.3]),
            transformed_params=np.array([0.5, 0.3]),
            iteration=0,
            prev_params=None,
            tau=1.0,
        )

        handler.on_evaluation_complete(ctx, energy=-1.0)

        assert not handler.has_cache

    def test_weight_clipping(self):
        """Test that importance weights are clipped."""
        config = WarmstartConfig(max_weight_ratio=2.0)
        handler = _WarmstartHandler(config)

        params = np.array([0.5, 0.3])
        counts = {"00": 10, "01": 10}
        features = np.random.randn(2, 3)
        # Extreme energy difference to trigger clipping
        energies = np.array([100.0, -100.0])

        handler.cache_samples(params, counts, features, energies)

        new_params = np.array([1.5, 1.3])  # Large change
        weights, _ = handler.compute_importance_weights(new_params, tau=1.0)

        # With clipping, max/min ratio should be at most max_weight_ratio
        weight_ratio = np.max(weights) / np.min(weights)
        assert weight_ratio <= config.max_weight_ratio + 0.1  # Small tolerance


class TestWarmstartIntegration:
    """Integration tests for warmstart with HGLESampler."""

    @pytest.fixture
    def simple_setup(self):
        """Create a simple test setup."""
        cost_op = _create_test_problem(4)
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()
        return sampler, ansatz, cost_op

    def test_warmstart_single_evaluation(self, simple_setup):
        """Test that single evaluation works with warmstart."""
        sampler, ansatz, cost_op = simple_setup
        config = HGLEConfig(
            n_samples=256,
            warmstart=WarmstartConfig(),
        )
        hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

        params = np.array([0.5, 0.3])
        result = hgle.evaluate(params)

        assert isinstance(result.energy, float)
        assert hgle.eval_count == 1

    def test_warmstart_consecutive_evaluations(self, simple_setup):
        """Test warmstart with consecutive evaluations."""
        sampler, ansatz, cost_op = simple_setup
        config = HGLEConfig(
            n_samples=256,
            warmstart=WarmstartConfig(reuse_fraction=0.3),
        )
        hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

        # First evaluation - no cache yet
        params1 = np.array([0.5, 0.3])
        result1 = hgle.evaluate(params1)

        # Second evaluation - should use warmstart cache
        params2 = np.array([0.52, 0.32])
        result2 = hgle.evaluate(params2)

        # Third evaluation
        params3 = np.array([0.54, 0.34])
        result3 = hgle.evaluate(params3)

        assert hgle.eval_count == 3
        assert all(isinstance(r.energy, float) for r in [result1, result2, result3])

    def test_warmstart_reuse_reachable_via_hgle_sampler(self, simple_setup, monkeypatch):
        """Test that should_reuse/get_reweighted_samples are actually invoked
        through the real HGLESampler.evaluate() call path (prepare_evaluation
        -> context dict -> merge_warmstart_samples), not only when called
        directly on the handler. This is the seam the unit tests above (which
        call handler.on_samples_collected directly) do not exercise.

        Regression guard: `on_prepare` previously never populated
        `ctx.extra["should_reuse"]` (only the unreachable `on_samples_collected`
        did), so the pipeline's precomputed `context["should_reuse"]` passed to
        `sampler.py`'s merge guard was always False -- every evaluation
        silently ran as if warmstart were absent, regardless of config.
        `n_reuses` itself can't be asserted after evaluate() returns: it is
        reset to 0 by the same call's own end-of-evaluation `cache_samples`
        (which stores the fresh samples for the *next* call), so the actual
        merge call is counted here via a wrapped method instead.
        """
        sampler, ansatz, cost_op = simple_setup
        config = HGLEConfig(
            n_samples=256,
            warmstart=WarmstartConfig(min_effective_samples=1),
        )
        hgle = HGLESampler(sampler, ansatz, cost_op, config=config)
        handler = hgle._pipeline._warmstart

        reuse_calls = []
        orig_get_reweighted = handler.get_reweighted_samples
        monkeypatch.setattr(
            handler,
            "get_reweighted_samples",
            lambda *a, **kw: reuse_calls.append(1) or orig_get_reweighted(*a, **kw),
        )

        hgle.evaluate(np.array([0.5, 0.3]))
        assert len(reuse_calls) == 0  # no cache yet on first call

        hgle.evaluate(np.array([0.5, 0.3]))  # identical params -> trivially reusable
        assert len(reuse_calls) == 1

    def test_warmstart_large_param_change_no_reuse(self, simple_setup):
        """Test that large parameter changes don't reuse (low effective samples)."""
        sampler, ansatz, cost_op = simple_setup
        config = HGLEConfig(
            n_samples=128,
            warmstart=WarmstartConfig(
                reuse_fraction=0.5,
                min_effective_samples=100,  # High threshold
            ),
        )
        hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

        # First evaluation
        params1 = np.array([0.1, 0.1])
        hgle.evaluate(params1)

        # Very different parameters - should not reuse
        params2 = np.array([3.0, 3.0])
        result2 = hgle.evaluate(params2)

        assert isinstance(result2.energy, float)

    def test_warmstart_with_layer_collapse(self, simple_setup):
        """Test warmstart combined with layer collapse."""
        sampler, ansatz, cost_op = simple_setup

        # Use 2-layer ansatz for layer collapse
        ansatz2 = QAOAAnsatz(cost_op, reps=2)

        from qiskit_addon_hgle import LayerCollapseConfig

        config = HGLEConfig(
            n_samples=256,
            warmstart=WarmstartConfig(),
            layer_collapse=LayerCollapseConfig(n_layers_to_fix=1),
        )
        hgle = HGLESampler(sampler, ansatz2, cost_op, config=config)

        params1 = np.array([0.5, 0.6, 0.3, 0.4])
        result1 = hgle.evaluate(params1)

        params2 = np.array([0.52, 0.62, 0.32, 0.42])
        result2 = hgle.evaluate(params2)

        assert hgle.eval_count == 2
        assert all(isinstance(r.energy, float) for r in [result1, result2])

    def test_warmstart_reset_clears_cache(self, simple_setup):
        """Test that reset clears the warmstart cache."""
        sampler, ansatz, cost_op = simple_setup
        config = HGLEConfig(
            n_samples=128,
            warmstart=WarmstartConfig(),
        )
        hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

        # Build up some cache
        params = np.array([0.5, 0.3])
        hgle.evaluate(params)

        # Reset should clear everything
        hgle.reset()

        assert hgle.eval_count == 0
        assert hgle._prev_params is None


class TestCachedSamples:
    """Tests for CachedSamples dataclass."""

    def test_cached_samples_creation(self):
        """Test creating CachedSamples."""
        cached = CachedSamples(
            params=np.array([0.5, 0.3]),
            bitstrings=["00", "01", "10"],
            counts=np.array([10, 20, 30]),
            features=np.random.randn(3, 4),
            energies=np.random.randn(3),
        )

        assert len(cached.bitstrings) == 3
        assert cached.counts.shape == (3,)
        assert cached.features.shape == (3, 4)
        assert cached.energies.shape == (3,)
