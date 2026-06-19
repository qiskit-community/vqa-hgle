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
        assert config.kernel_lengthscale == 1.0
        assert config.kernel_variance == 1.0
        assert config.noise_variance == 0.1
        assert config.ucb_kappa == 2.0
        assert config.max_training_points == 100
        assert config.improvement_threshold == 0.01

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
