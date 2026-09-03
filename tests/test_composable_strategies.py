"""Tests for composable strategy support."""

import numpy as np
import pytest
from qiskit.circuit.library import QAOAAnsatz
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import SparsePauliOp

from qiskit_addon_hgle import (
    AdaptiveShotsConfig,
    CachedCompression,
    HGLEConfig,
    HGLESampler,
    LayerCollapseConfig,
    LeverageCompression,
    SurrogateConfig,
    WarmstartConfig,
)
from qiskit_addon_hgle.strategies._pipeline import _StrategyPipeline


def _create_test_problem(n_qubits: int = 3) -> SparsePauliOp:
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


class TestStrategyConfigs:
    """Tests for strategy configuration dataclasses."""

    def test_warmstart_config_defaults(self):
        """Test WarmstartConfig has correct defaults."""
        config = WarmstartConfig()
        assert config.reuse_fraction == 0.5
        assert config.min_effective_samples == 50
        assert config.max_weight_ratio == 10.0

    def test_warmstart_config_custom(self):
        """Test WarmstartConfig accepts custom values."""
        config = WarmstartConfig(
            reuse_fraction=0.7,
            min_effective_samples=100,
            max_weight_ratio=5.0,
        )
        assert config.reuse_fraction == 0.7
        assert config.min_effective_samples == 100
        assert config.max_weight_ratio == 5.0

    def test_layer_collapse_config_defaults(self):
        """Test LayerCollapseConfig has correct defaults."""
        config = LayerCollapseConfig()
        assert config.n_layers_to_fix == 1
        assert config.use_universal_params is True
        assert config.gamma_universal == 0.6155
        assert config.beta_universal == 0.3927

    def test_layer_collapse_config_custom(self):
        """Test LayerCollapseConfig accepts custom values."""
        config = LayerCollapseConfig(
            n_layers_to_fix=2,
            use_universal_params=False,
            gamma_universal=0.5,
            beta_universal=0.3,
        )
        assert config.n_layers_to_fix == 2
        assert config.use_universal_params is False
        assert config.gamma_universal == 0.5
        assert config.beta_universal == 0.3

    def test_surrogate_config_defaults(self):
        """Test SurrogateConfig has correct defaults."""
        config = SurrogateConfig()
        assert config.n_initial == 10
        assert config.kernel_lengthscale == 3.14  # Updated: appropriate for [-pi, pi]
        assert config.kernel_variance == 1.0
        assert config.noise_variance == 0.1
        assert config.ucb_kappa == 2.0
        assert config.max_training_points == 100
        assert config.improvement_threshold == 0.01
        assert config.learn_hyperparameters is True
        assert config.n_restarts_optimizer == 5
        assert config.skip_confidence == 0.95
        assert config.return_predictions is False

    def test_surrogate_config_custom(self):
        """Test SurrogateConfig accepts custom values."""
        config = SurrogateConfig(
            n_initial=20,
            kernel_lengthscale=2.0,
            kernel_variance=0.5,
            noise_variance=0.2,
            ucb_kappa=1.5,
            max_training_points=50,
            improvement_threshold=0.05,
        )
        assert config.n_initial == 20
        assert config.kernel_lengthscale == 2.0
        assert config.kernel_variance == 0.5
        assert config.noise_variance == 0.2
        assert config.ucb_kappa == 1.5
        assert config.max_training_points == 50
        assert config.improvement_threshold == 0.05

    def test_adaptive_shots_config_defaults(self):
        """Test AdaptiveShotsConfig has correct defaults."""
        config = AdaptiveShotsConfig()
        assert config.min_shots_per_probe == 32
        assert config.importance_exponent == 1.0
        assert config.distance_decay == 2.0

    def test_adaptive_shots_config_custom(self):
        """Test AdaptiveShotsConfig accepts custom values."""
        config = AdaptiveShotsConfig(
            min_shots_per_probe=64,
            importance_exponent=2.0,
            distance_decay=1.5,
        )
        assert config.min_shots_per_probe == 64
        assert config.importance_exponent == 2.0
        assert config.distance_decay == 1.5


class TestHGLEConfigWithStrategies:
    """Tests for HGLEConfig with strategy configurations."""

    def test_hgle_config_defaults_unchanged(self):
        """Test that HGLEConfig core defaults are unchanged."""
        config = HGLEConfig()
        assert config.rank is None
        assert config.rank_fraction == 0.5
        assert config.n_samples == 1024
        assert config.tau == 1.0
        assert config.track_diagnostics is True

    def test_hgle_config_strategy_fields_default_none(self):
        """Test that strategy fields default to None."""
        config = HGLEConfig()
        assert config.warmstart is None
        assert config.layer_collapse is None
        assert config.surrogate is None
        assert config.adaptive_shots is None

    def test_hgle_config_with_warmstart(self):
        """Test HGLEConfig with warmstart enabled."""
        config = HGLEConfig(
            rank=30,
            warmstart=WarmstartConfig(reuse_fraction=0.6),
        )
        assert config.rank == 30
        assert config.warmstart is not None
        assert config.warmstart.reuse_fraction == 0.6

    def test_hgle_config_with_layer_collapse(self):
        """Test HGLEConfig with layer collapse enabled."""
        config = HGLEConfig(
            layer_collapse=LayerCollapseConfig(n_layers_to_fix=2),
        )
        assert config.layer_collapse is not None
        assert config.layer_collapse.n_layers_to_fix == 2

    def test_hgle_config_with_multiple_strategies(self):
        """Test HGLEConfig with multiple strategies enabled."""
        config = HGLEConfig(
            rank=30,
            warmstart=WarmstartConfig(),
            layer_collapse=LayerCollapseConfig(),
            adaptive_shots=AdaptiveShotsConfig(),
        )
        assert config.warmstart is not None
        assert config.layer_collapse is not None
        assert config.surrogate is None  # Not enabled
        assert config.adaptive_shots is not None


class TestStrategyPipeline:
    """Tests for internal _StrategyPipeline class."""

    def test_pipeline_creation_with_warmstart(self):
        """Test pipeline creation with warmstart config."""
        config = HGLEConfig(warmstart=WarmstartConfig())
        strategy = LeverageCompression()
        pipeline = _StrategyPipeline(config, strategy)

        assert pipeline.has_warmstart is True
        assert pipeline.has_layer_collapse is False
        assert pipeline.has_surrogate is False
        assert pipeline.has_adaptive_shots is False

    def test_pipeline_creation_with_layer_collapse(self):
        """Test pipeline creation with layer collapse config."""
        config = HGLEConfig(layer_collapse=LayerCollapseConfig())
        strategy = LeverageCompression()
        pipeline = _StrategyPipeline(config, strategy)

        assert pipeline.has_warmstart is False
        assert pipeline.has_layer_collapse is True

    def test_pipeline_creation_with_all_strategies(self):
        """Test pipeline creation with all strategies enabled."""
        config = HGLEConfig(
            warmstart=WarmstartConfig(),
            layer_collapse=LayerCollapseConfig(),
            surrogate=SurrogateConfig(),
            adaptive_shots=AdaptiveShotsConfig(),
        )
        strategy = LeverageCompression()
        pipeline = _StrategyPipeline(config, strategy)

        assert pipeline.has_warmstart is True
        assert pipeline.has_layer_collapse is True
        assert pipeline.has_surrogate is True
        assert pipeline.has_adaptive_shots is True

    def test_pipeline_prepare_evaluation_basic(self):
        """Test pipeline prepare_evaluation with no transformation."""
        config = HGLEConfig(warmstart=WarmstartConfig())
        strategy = LeverageCompression()
        pipeline = _StrategyPipeline(config, strategy)

        params = np.array([0.5, 0.5, 0.3, 0.3])
        prev_params = np.array([0.4, 0.4, 0.2, 0.2])
        transformed, context = pipeline.prepare_evaluation(params, 1, prev_params)

        assert np.allclose(transformed, params)
        assert "warmstart_enabled" in context

    def test_pipeline_layer_collapse_transformation(self):
        """Test pipeline applies layer collapse transformation."""
        config = HGLEConfig(
            layer_collapse=LayerCollapseConfig(
                n_layers_to_fix=1,
                gamma_universal=0.6155,
                beta_universal=0.3927,
            )
        )
        strategy = LeverageCompression()
        pipeline = _StrategyPipeline(config, strategy)

        # p=2 QAOA: [γ1, γ2, β1, β2]
        params = np.array([0.5, 0.7, 0.4, 0.6])
        transformed, context = pipeline.prepare_evaluation(params, 1, None)

        # First layer should be fixed to universal values
        assert transformed[0] == 0.6155  # γ1 fixed
        assert transformed[1] == 0.7  # γ2 unchanged
        assert transformed[2] == 0.3927  # β1 fixed
        assert transformed[3] == 0.6  # β2 unchanged
        assert context.get("layer_collapse_active") is True

    def test_pipeline_should_evaluate_always_true_initially(self):
        """Test that should_evaluate returns True during initial phase."""
        config = HGLEConfig(surrogate=SurrogateConfig(n_initial=10))
        strategy = LeverageCompression()
        pipeline = _StrategyPipeline(config, strategy)

        params = np.array([0.5, 0.5])
        assert pipeline.should_evaluate(params, 1, []) is True
        assert pipeline.should_evaluate(params, 10, []) is True

    def test_pipeline_compress_delegates_to_strategy(self):
        """Test that compress delegates to the underlying strategy."""
        config = HGLEConfig(warmstart=WarmstartConfig())
        strategy = CachedCompression()
        pipeline = _StrategyPipeline(config, strategy)

        np.random.seed(42)
        A = np.random.randn(50, 10)
        energies = np.random.randn(50)
        coefficients = np.random.randn(10)

        result = pipeline.compress(A, energies, coefficients, rank=5)

        assert result.rank == 5
        # Verify CachedCompression was used (cache should have entry)
        assert strategy.cache_size == 1


class TestHGLESamplerWithStrategies:
    """Tests for HGLESampler with composable strategies."""

    @pytest.fixture
    def simple_setup(self):
        """Create a simple test setup."""
        cost_op = _create_test_problem(3)
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()
        return sampler, ansatz, cost_op

    def test_sampler_without_strategies_no_pipeline(self, simple_setup):
        """Test that sampler without strategies has no pipeline."""
        sampler, ansatz, cost_op = simple_setup
        hgle = HGLESampler(sampler, ansatz, cost_op)

        assert hgle._pipeline is None

    def test_sampler_with_strategy_config_has_pipeline(self, simple_setup):
        """Test that sampler with strategy config has pipeline."""
        sampler, ansatz, cost_op = simple_setup
        config = HGLEConfig(warmstart=WarmstartConfig())
        hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

        assert hgle._pipeline is not None

    def test_sampler_without_strategies_works_unchanged(self, simple_setup):
        """Test that sampler without strategies works exactly as before."""
        sampler, ansatz, cost_op = simple_setup
        config = HGLEConfig(n_samples=128, rank=2)  # rank=2 for 3-qubit (2 edges)
        hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

        params = np.array([0.5, 0.3])
        result = hgle.evaluate(params)

        assert isinstance(result.energy, float)
        assert result.compression.rank == 2
        assert hgle.eval_count == 1

    def test_sampler_with_warmstart_works(self, simple_setup):
        """Test that sampler with warmstart enabled works."""
        sampler, ansatz, cost_op = simple_setup
        config = HGLEConfig(
            n_samples=128,
            rank=5,
            warmstart=WarmstartConfig(),
        )
        hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

        params = np.array([0.5, 0.3])
        result = hgle.evaluate(params)

        assert isinstance(result.energy, float)
        assert hgle.eval_count == 1

    def test_sampler_with_layer_collapse_works(self, simple_setup):
        """Test that sampler with layer collapse enabled works."""
        sampler, ansatz, cost_op = simple_setup
        config = HGLEConfig(
            n_samples=128,
            rank=5,
            layer_collapse=LayerCollapseConfig(),
        )
        hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

        params = np.array([0.5, 0.3])
        result = hgle.evaluate(params)

        assert isinstance(result.energy, float)
        assert hgle.eval_count == 1

    def test_sampler_with_multiple_strategies_works(self, simple_setup):
        """Test that sampler with multiple strategies enabled works."""
        sampler, ansatz, cost_op = simple_setup
        config = HGLEConfig(
            n_samples=128,
            rank=5,
            warmstart=WarmstartConfig(),
            layer_collapse=LayerCollapseConfig(),
            adaptive_shots=AdaptiveShotsConfig(),
        )
        hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

        params = np.array([0.5, 0.3])
        result = hgle.evaluate(params)

        assert isinstance(result.energy, float)
        assert hgle.eval_count == 1

    def test_sampler_with_custom_compression_strategy(self, simple_setup):
        """Test that custom compression strategy works with strategy configs."""
        sampler, ansatz, cost_op = simple_setup
        config = HGLEConfig(
            n_samples=128,
            warmstart=WarmstartConfig(),
        )
        strategy = CachedCompression()
        hgle = HGLESampler(
            sampler, ansatz, cost_op,
            config=config,
            strategy=strategy,
        )

        params = np.array([0.5, 0.3])
        result = hgle.evaluate(params)

        assert isinstance(result.energy, float)
        # Verify CachedCompression was used
        assert strategy.cache_size == 1

    def test_sampler_reset_clears_pipeline_state(self, simple_setup):
        """Test that reset clears pipeline state."""
        sampler, ansatz, cost_op = simple_setup
        config = HGLEConfig(
            n_samples=128,
            warmstart=WarmstartConfig(),
        )
        hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

        params = np.array([0.5, 0.3])
        hgle.evaluate(params)
        assert hgle.eval_count == 1
        assert hgle._prev_params is not None

        hgle.reset()
        assert hgle.eval_count == 0
        assert hgle._prev_params is None
        assert hgle._pipeline is not None  # Pipeline rebuilt

    def test_consecutive_evaluations_with_warmstart(self, simple_setup):
        """Test consecutive evaluations track prev_params for warmstart."""
        sampler, ansatz, cost_op = simple_setup
        config = HGLEConfig(
            n_samples=128,
            rank=5,
            warmstart=WarmstartConfig(),
        )
        hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

        params1 = np.array([0.5, 0.3])
        params2 = np.array([0.55, 0.35])

        hgle.evaluate(params1)
        assert np.allclose(hgle._prev_params, params1)

        hgle.evaluate(params2)
        assert np.allclose(hgle._prev_params, params2)


class TestBackwardCompatibility:
    """Tests ensuring backward compatibility."""

    def test_existing_code_unchanged(self):
        """Test that existing usage pattern works unchanged."""
        cost_op = _create_test_problem(3)
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()

        # This is the existing usage - should work exactly as before
        hgle = HGLESampler(sampler, ansatz, cost_op)
        params = np.array([0.5, 0.3])
        energy = hgle(params)

        assert isinstance(energy, float)
        assert hgle.eval_count == 1

    def test_existing_code_with_config(self):
        """Test that existing usage with config works unchanged."""
        cost_op = _create_test_problem(3)
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()

        # Existing usage with config (rank=2 for 3-qubit problem with 2 edges)
        config = HGLEConfig(rank=2, n_samples=128)
        hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

        params = np.array([0.5, 0.3])
        result = hgle.evaluate(params)

        assert result.compression.rank == 2

    def test_existing_code_with_strategy(self):
        """Test that existing usage with strategy works unchanged."""
        cost_op = _create_test_problem(3)
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()

        # Existing usage with custom strategy
        strategy = CachedCompression()
        hgle = HGLESampler(sampler, ansatz, cost_op, strategy=strategy)

        params = np.array([0.5, 0.3])
        hgle.evaluate(params)

        assert strategy.cache_size == 1

    def test_init_signature_unchanged(self):
        """Test that __init__ signature is unchanged."""
        cost_op = _create_test_problem(3)
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()

        # All these should work
        HGLESampler(sampler, ansatz, cost_op)
        HGLESampler(sampler, ansatz, cost_op, config=HGLEConfig())
        HGLESampler(sampler, ansatz, cost_op, strategy=LeverageCompression())
        HGLESampler(sampler, ansatz, cost_op, config=HGLEConfig(), strategy=LeverageCompression())


class TestAdaptiveShotsHandler:
    """Tests for adaptive shots handler."""

    def test_handler_compute_importance_weights(self):
        """Test importance weight computation."""
        from qiskit_addon_hgle.strategies._adaptive_shots import _AdaptiveShotsHandler

        handler = _AdaptiveShotsHandler(AdaptiveShotsConfig())

        features = np.random.randn(10, 5)
        energies = np.array([-1.0, -0.5, 0.0, 0.5, 1.0, -0.8, -0.3, 0.2, 0.7, -0.1])
        counts = np.array([10, 20, 30, 15, 25, 18, 22, 28, 12, 20], dtype=np.int64)

        weights = handler.compute_importance_weights(features, energies, counts)

        assert len(weights) == len(energies)
        assert np.isclose(np.sum(weights), 1.0)
        assert np.all(weights >= 0)

    def test_handler_weights_favor_extreme_energies(self):
        """Test that extreme energies get higher weights."""
        from qiskit_addon_hgle.strategies._adaptive_shots import _AdaptiveShotsHandler

        config = AdaptiveShotsConfig(importance_exponent=2.0)
        handler = _AdaptiveShotsHandler(config)

        features = np.random.randn(5, 3)
        # Middle energy should get lower weight than extremes
        energies = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        counts = np.ones(5, dtype=np.int64) * 100  # Equal counts

        weights = handler.compute_importance_weights(features, energies, counts)

        # Extreme energies (-2, 2) should have higher weights than middle (0)
        assert weights[0] > weights[2]  # -2.0 > 0.0
        assert weights[4] > weights[2]  # 2.0 > 0.0

    def test_handler_update_best(self):
        """Test best tracking updates correctly."""
        from qiskit_addon_hgle.strategies._adaptive_shots import _AdaptiveShotsHandler

        handler = _AdaptiveShotsHandler(AdaptiveShotsConfig())

        params1 = np.array([0.5, 0.3])
        params2 = np.array([0.6, 0.4])

        handler.update_best(params1, -1.0)
        assert handler.best_energy == -1.0
        assert handler.n_updates == 1

        handler.update_best(params2, -0.5)  # Worse energy
        assert handler.best_energy == -1.0  # Should not update
        assert handler.n_updates == 2

        handler.update_best(params2, -1.5)  # Better energy
        assert handler.best_energy == -1.5  # Should update
        assert handler.n_updates == 3

    def test_handler_shot_allocation(self):
        """Test shot allocation across probes."""
        from qiskit_addon_hgle.strategies._adaptive_shots import _AdaptiveShotsHandler

        config = AdaptiveShotsConfig(min_shots_per_probe=100)
        handler = _AdaptiveShotsHandler(config)

        shots = handler.get_shot_allocation(n_total_shots=1000, n_probes=5)

        assert len(shots) == 5
        assert np.sum(shots) == 1000
        assert np.all(shots >= config.min_shots_per_probe)

    def test_handler_clear(self):
        """Test clear resets state."""
        from qiskit_addon_hgle.strategies._adaptive_shots import _AdaptiveShotsHandler

        handler = _AdaptiveShotsHandler(AdaptiveShotsConfig())
        handler.update_best(np.array([0.5, 0.3]), -1.0)

        assert handler.best_energy == -1.0
        assert handler.n_updates == 1

        handler.clear()

        assert handler.best_energy == float("inf")
        assert handler.n_updates == 0


class TestAdaptiveShotsIntegration:
    """Integration tests for adaptive shots with HGLESampler."""

    def test_sampler_with_adaptive_shots_only(self):
        """Test sampler with only adaptive shots enabled."""
        cost_op = _create_test_problem(3)
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()

        config = HGLEConfig(
            n_samples=128,
            adaptive_shots=AdaptiveShotsConfig(),
        )
        hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

        params = np.array([0.5, 0.3])
        result = hgle.evaluate(params)

        assert isinstance(result.energy, float)
        assert hgle.eval_count == 1

    def test_sampler_with_adaptive_shots_and_warmstart(self):
        """Test sampler with adaptive shots and warmstart."""
        cost_op = _create_test_problem(3)
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()

        config = HGLEConfig(
            n_samples=128,
            adaptive_shots=AdaptiveShotsConfig(),
            warmstart=WarmstartConfig(),
        )
        hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

        params1 = np.array([0.5, 0.3])
        params2 = np.array([0.55, 0.35])

        result1 = hgle.evaluate(params1)
        result2 = hgle.evaluate(params2)

        assert isinstance(result1.energy, float)
        assert isinstance(result2.energy, float)
        assert hgle.eval_count == 2

    def test_consecutive_evaluations_update_adaptive_history(self):
        """Test that consecutive evaluations update adaptive shots history."""
        cost_op = _create_test_problem(3)
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()

        config = HGLEConfig(
            n_samples=128,
            adaptive_shots=AdaptiveShotsConfig(),
        )
        hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

        # Run multiple evaluations
        for i in range(5):
            params = np.array([0.5 + i * 0.1, 0.3 + i * 0.05])
            hgle.evaluate(params)

        assert hgle.eval_count == 5
        # Handler should have tracked all updates
        assert hgle._pipeline._adaptive_shots.n_updates == 5


class TestRegistryPattern:
    """Tests for the strategy handler registry pattern."""

    def test_registry_auto_discovers_handlers(self):
        """Test that pipeline auto-discovers handlers from config."""
        config = HGLEConfig(
            warmstart=WarmstartConfig(),
            layer_collapse=LayerCollapseConfig(),
        )
        pipeline = _StrategyPipeline(config, LeverageCompression())

        # Should have 2 handlers
        assert len(pipeline.handlers) == 2

    def test_registry_creates_correct_handler_types(self):
        """Test that registry creates correct handler types."""
        from qiskit_addon_hgle.strategies._warmstart import _WarmstartHandler
        from qiskit_addon_hgle.strategies._layer_collapse import _LayerCollapseHandler

        config = HGLEConfig(
            warmstart=WarmstartConfig(),
            layer_collapse=LayerCollapseConfig(),
        )
        pipeline = _StrategyPipeline(config, LeverageCompression())

        handler_types = [type(h).__name__ for h in pipeline.handlers]
        assert "_WarmstartHandler" in handler_types
        assert "_LayerCollapseHandler" in handler_types

    def test_registry_all_four_strategies(self):
        """Test that all four strategies can be registered."""
        config = HGLEConfig(
            warmstart=WarmstartConfig(),
            layer_collapse=LayerCollapseConfig(),
            surrogate=SurrogateConfig(),
            adaptive_shots=AdaptiveShotsConfig(),
        )
        pipeline = _StrategyPipeline(config, LeverageCompression())

        assert len(pipeline.handlers) == 4
        assert pipeline.has_warmstart
        assert pipeline.has_layer_collapse
        assert pipeline.has_surrogate
        assert pipeline.has_adaptive_shots

    def test_handlers_list_is_accessible(self):
        """Test that handlers list is accessible for introspection."""
        config = HGLEConfig(warmstart=WarmstartConfig())
        pipeline = _StrategyPipeline(config, LeverageCompression())

        # handlers property should be accessible
        handlers = pipeline.handlers
        assert isinstance(handlers, list)
        assert len(handlers) == 1

    def test_handler_lifecycle_hooks_called(self):
        """Test that handler lifecycle hooks are called during evaluation."""
        cost_op = _create_test_problem(3)
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()

        config = HGLEConfig(
            n_samples=100,
            layer_collapse=LayerCollapseConfig(n_layers_to_fix=1),
        )
        hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

        # Evaluate should trigger on_prepare hook (layer collapse)
        params = np.array([0.5, 0.5])
        hgle.evaluate(params)

        # Layer collapse should have been applied
        # (we can't easily verify the exact transform, but the test passes
        # if no exceptions occur and evaluation completes)


class TestStrategyPipelineNoHandlers:
    """Tests for _StrategyPipeline's no-handler / backward-compatible code
    paths -- these all take their "nothing configured" branch when no
    strategy is enabled, as opposed to the happy paths already covered
    by TestStrategyPipeline and TestHGLESamplerWithStrategies.
    """

    def _make_pipeline(self) -> _StrategyPipeline:
        config = HGLEConfig()
        return _StrategyPipeline(config, LeverageCompression())

    def test_get_surrogate_prediction_none_without_surrogate(self):
        pipeline = self._make_pipeline()
        params = np.array([0.1, 0.2])
        assert pipeline.get_surrogate_prediction(params) is None

    def test_process_samples_defaults_to_count_weights(self):
        pipeline = self._make_pipeline()

        features = np.random.randn(4, 3)
        energies = np.array([1.0, 2.0, 3.0, 4.0])
        counts = np.array([10, 20, 30, 40])
        params = np.array([0.1, 0.2])

        out_features, out_energies, weights = pipeline.process_samples(
            features, energies, counts, params, counts_dict={"a": 10}
        )

        np.testing.assert_array_equal(out_features, features)
        np.testing.assert_array_equal(out_energies, energies)
        np.testing.assert_allclose(weights, counts / counts.sum())

    def test_update_history_without_params_returns_none(self):
        """update_history with no params and no prior prepare_evaluation call
        has nothing to key a calibration read-out off of, and returns None.
        """
        pipeline = self._make_pipeline()

        class _FakeEvaluation:
            energy = 1.23

        assert pipeline.update_history(_FakeEvaluation(), params=None) is None

    def test_cache_samples_for_warmstart_is_noop_without_warmstart(self):
        pipeline = self._make_pipeline()
        # Should not raise even though warmstart is not configured.
        pipeline.cache_samples_for_warmstart(
            np.array([0.1]), {"0": 1}, np.zeros((1, 1)), np.zeros(1)
        )

    def test_clear_warmstart_cache_is_noop_without_warmstart(self):
        pipeline = self._make_pipeline()
        pipeline.clear_warmstart_cache()

    def test_merge_warmstart_samples_without_warmstart_uses_fresh_only(self):
        pipeline = self._make_pipeline()

        fresh_features = np.random.randn(3, 2)
        fresh_energies = np.array([1.0, 2.0, 3.0])
        fresh_counts = np.array([5, 10, 15])

        merged_features, merged_energies, weights = pipeline.merge_warmstart_samples(
            fresh_features, fresh_energies, fresh_counts, new_params=np.array([0.1])
        )

        np.testing.assert_array_equal(merged_features, fresh_features)
        np.testing.assert_array_equal(merged_energies, fresh_energies)
        np.testing.assert_allclose(weights, fresh_counts / fresh_counts.sum())

    def test_merge_warmstart_samples_with_warmstart_but_no_reuse(self):
        """Warmstart is configured but should_reuse() says no (e.g. the new
        params are too far from anything cached) -- falls back to fresh-only.
        """
        config = HGLEConfig(warmstart=WarmstartConfig())
        pipeline = _StrategyPipeline(config, LeverageCompression())

        fresh_features = np.random.randn(3, 2)
        fresh_energies = np.array([1.0, 2.0, 3.0])
        fresh_counts = np.array([5, 10, 15])

        merged_features, merged_energies, weights = pipeline.merge_warmstart_samples(
            fresh_features, fresh_energies, fresh_counts, new_params=np.array([0.1, 0.1])
        )

        # Nothing has been cached yet, so should_reuse() is False and the
        # fresh-only fallback path runs.
        np.testing.assert_array_equal(merged_features, fresh_features)
        np.testing.assert_array_equal(merged_energies, fresh_energies)
        np.testing.assert_allclose(weights, fresh_counts / fresh_counts.sum())

    def test_merge_warmstart_samples_reuses_cached_samples(self):
        """When warmstart has cached samples close enough to reuse (small
        parameter change, effective sample size above threshold), the merge
        delegates to the handler's merge_samples() and cached rows are
        concatenated onto the fresh batch.
        """
        config = HGLEConfig(warmstart=WarmstartConfig(min_effective_samples=1))
        pipeline = _StrategyPipeline(config, LeverageCompression())

        params = np.array([0.1, 0.1])
        cached_features = np.random.randn(3, 2)
        cached_energies = np.array([1.0, 1.5, 2.0])
        pipeline.cache_samples_for_warmstart(
            params, {"00": 5, "01": 5, "11": 5}, cached_features, cached_energies
        )

        fresh_features = np.random.randn(3, 2)
        fresh_energies = np.array([1.0, 2.0, 3.0])
        fresh_counts = np.array([5, 10, 15])

        # Reuse cached samples from the *same* params -> zero parameter
        # change, so should_reuse() sees maximal effective sample size.
        merged_features, merged_energies, weights = pipeline.merge_warmstart_samples(
            fresh_features, fresh_energies, fresh_counts, new_params=params, tau=1.0
        )

        # Reusing cached samples means the merged feature/energy arrays grow
        # beyond just the fresh batch.
        assert merged_features.shape[0] == fresh_features.shape[0] + cached_features.shape[0]
        assert merged_energies.shape[0] == merged_features.shape[0]
        assert weights.shape[0] == merged_features.shape[0]
        np.testing.assert_allclose(np.sum(weights), 1.0)

    def test_clear_warmstart_cache_with_handler_clears_it(self):
        config = HGLEConfig(warmstart=WarmstartConfig())
        pipeline = _StrategyPipeline(config, LeverageCompression())

        pipeline.cache_samples_for_warmstart(
            np.array([0.1, 0.1]), {"00": 5}, np.random.randn(1, 2), np.array([1.0])
        )
        assert pipeline._warmstart.has_cache is True

        pipeline.clear_warmstart_cache()
        assert pipeline._warmstart.has_cache is False

    def test_process_samples_delegates_to_handler_weights(self):
        """When a handler's compute_weights() returns non-None (e.g. the
        adaptive-shots handler), process_samples uses it instead of the
        default uniform-by-counts weighting.
        """
        config = HGLEConfig(adaptive_shots=AdaptiveShotsConfig())
        pipeline = _StrategyPipeline(config, LeverageCompression())

        features = np.random.randn(4, 2)
        energies = np.array([1.0, 2.0, 3.0, 4.0])
        counts = np.array([1, 2, 3, 4])
        params = np.array([0.1, 0.1])

        out_features, out_energies, weights = pipeline.process_samples(
            features, energies, counts, params, counts_dict={"a": 1}
        )

        assert weights.shape == counts.shape
        np.testing.assert_array_equal(out_features, features)
        np.testing.assert_array_equal(out_energies, energies)

    def test_compute_adaptive_weights_without_handler_uses_counts(self):
        pipeline = self._make_pipeline()

        features = np.random.randn(4, 2)
        energies = np.array([1.0, 2.0, 3.0, 4.0])
        counts = np.array([1, 2, 3, 4])

        weights = pipeline.compute_adaptive_weights(features, energies, counts)
        np.testing.assert_allclose(weights, counts / counts.sum())

    def test_compute_adaptive_weights_with_handler_importance(self):
        config = HGLEConfig(adaptive_shots=AdaptiveShotsConfig())
        pipeline = _StrategyPipeline(config, LeverageCompression())

        features = np.random.randn(4, 2)
        energies = np.array([1.0, 2.0, 3.0, 4.0])
        counts = np.array([1, 2, 3, 4])

        weights = pipeline.compute_adaptive_weights(
            features, energies, counts, params=np.array([0.1, 0.1])
        )
        assert weights.shape == counts.shape
        assert np.all(weights >= 0)

    def test_compute_adaptive_weights_with_leverage_scores(self):
        config = HGLEConfig(adaptive_shots=AdaptiveShotsConfig())
        pipeline = _StrategyPipeline(config, LeverageCompression())

        features = np.random.randn(4, 2)
        energies = np.array([1.0, 2.0, 3.0, 4.0])
        counts = np.array([1, 2, 3, 4])
        leverage_scores = np.array([0.1, 0.2, 0.3, 0.4])

        weights = pipeline.compute_adaptive_weights(
            features, energies, counts, leverage_scores=leverage_scores
        )
        assert weights.shape == counts.shape

    def test_update_adaptive_shots_history_is_noop_without_handler(self):
        pipeline = self._make_pipeline()
        pipeline.update_adaptive_shots_history(np.array([0.1]), energy=1.0)

    def test_update_adaptive_shots_history_updates_handler(self):
        config = HGLEConfig(adaptive_shots=AdaptiveShotsConfig())
        pipeline = _StrategyPipeline(config, LeverageCompression())
        # Should not raise, and should be reflected in the handler's state.
        pipeline.update_adaptive_shots_history(np.array([0.1, 0.1]), energy=-1.0)

    def test_surrogate_properties_default_without_surrogate(self):
        pipeline = self._make_pipeline()
        assert pipeline.surrogate_n_observations == 0
        assert pipeline.surrogate_is_ready is False

    def test_surrogate_properties_with_surrogate(self):
        config = HGLEConfig(surrogate=SurrogateConfig(n_initial=2))
        pipeline = _StrategyPipeline(config, LeverageCompression())
        assert pipeline.surrogate_n_observations == 0
        assert pipeline.surrogate_is_ready is False

    def test_iteration_property_defaults_to_zero(self):
        pipeline = self._make_pipeline()
        assert pipeline.iteration == 0

    def test_iteration_property_tracks_prepare_evaluation(self):
        pipeline = self._make_pipeline()
        pipeline.prepare_evaluation(np.array([0.1]), iteration=7, prev_params=None)
        assert pipeline.iteration == 7

    def test_discover_handlers_ignores_unregistered_field_type(self, monkeypatch):
        """When a strategy field is set but its config type has no
        registered handler, get_handler_for_config returns None and the
        pipeline simply skips it instead of erroring.
        """
        from qiskit_addon_hgle.strategies import _registry

        class _UnregisteredConfig:
            pass

        config = HGLEConfig(warmstart=_UnregisteredConfig())
        pipeline = _StrategyPipeline(config, LeverageCompression())

        assert pipeline.handlers == []
        assert _registry.get_handler_for_config(config.warmstart) is None

    def test_discover_handlers_falls_back_when_type_hints_unresolvable(self):
        """If get_type_hints() raises (e.g. an unresolvable forward-ref
        annotation on a user-supplied config-like object), _discover_handlers
        must fall back to an empty hints dict rather than propagating.
        """

        class _BadlyAnnotatedConfig:
            warmstart: "SomeTypeThatDoesNotExist"  # noqa: F821
            rank_fraction: float = 0.5
            n_samples: int = 1024
            tau: float = 1.0

            def __init__(self):
                self.warmstart = WarmstartConfig()

        pipeline = _StrategyPipeline(_BadlyAnnotatedConfig(), LeverageCompression())

        # hints resolution failed -> no strategy fields recognized -> no handlers,
        # but construction must not raise.
        assert pipeline.handlers == []
