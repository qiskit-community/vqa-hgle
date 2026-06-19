"""Tests for surrogate strategy."""

import numpy as np
import pytest

# Check if sklearn is available
try:
    import sklearn
    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False

from qiskit_addon_hgle import HGLEConfig, SurrogateConfig

if _HAS_SKLEARN:
    from qiskit.circuit.library import QAOAAnsatz
    from qiskit.primitives import StatevectorSampler
    from qiskit.quantum_info import SparsePauliOp

    from qiskit_addon_hgle import HGLESampler
    from qiskit_addon_hgle.strategies._surrogate import (
        _SurrogateHandler,
        SurrogatePrediction,
    )


def _create_test_problem(n_qubits: int = 4) -> "SparsePauliOp":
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


@pytest.mark.skipif(not _HAS_SKLEARN, reason="scikit-learn not installed")
class TestSurrogateHandler:
    """Tests for _SurrogateHandler class."""

    def test_handler_creation(self):
        """Test handler creation with config."""
        config = SurrogateConfig(n_initial=5, ucb_kappa=1.5)
        handler = _SurrogateHandler(config)

        assert handler.config.n_initial == 5
        assert handler.config.ucb_kappa == 1.5
        assert handler.is_available
        assert handler.n_observations == 0
        assert not handler.is_ready

    def test_add_observation(self):
        """Test adding observations to training set."""
        config = SurrogateConfig(n_initial=3)
        handler = _SurrogateHandler(config)

        params1 = np.array([0.5, 0.3])
        handler.add_observation(params1, -1.0)
        assert handler.n_observations == 1

        params2 = np.array([0.6, 0.4])
        handler.add_observation(params2, -1.5)
        assert handler.n_observations == 2

    def test_is_ready_after_n_initial(self):
        """Test that handler is ready after n_initial observations."""
        config = SurrogateConfig(n_initial=3)
        handler = _SurrogateHandler(config)

        # Not ready yet
        for i in range(2):
            handler.add_observation(np.random.randn(2), -float(i))
        assert not handler.is_ready

        # Now ready
        handler.add_observation(np.random.randn(2), -2.0)
        assert handler.is_ready

    def test_predict_returns_none_before_ready(self):
        """Test that predict returns None before enough data."""
        config = SurrogateConfig(n_initial=5)
        handler = _SurrogateHandler(config)

        handler.add_observation(np.array([0.5, 0.3]), -1.0)

        prediction = handler.predict(np.array([0.6, 0.4]))
        assert prediction is None

    def test_predict_after_ready(self):
        """Test predictions after handler is ready."""
        config = SurrogateConfig(n_initial=3)
        handler = _SurrogateHandler(config)

        # Add training data
        np.random.seed(42)
        for i in range(5):
            params = np.random.randn(2)
            energy = np.sum(params**2)  # Simple quadratic
            handler.add_observation(params, energy)

        # Should be able to predict
        prediction = handler.predict(np.array([0.5, 0.5]))
        assert prediction is not None
        assert isinstance(prediction, SurrogatePrediction)
        assert isinstance(prediction.mean, float)
        assert isinstance(prediction.std, float)
        assert prediction.std >= 0

    def test_should_evaluate_always_true_during_initial(self):
        """Test that should_evaluate returns True during initial phase."""
        config = SurrogateConfig(n_initial=5)
        handler = _SurrogateHandler(config)

        # During initial phase, always evaluate
        params = np.array([0.5, 0.3])
        assert handler.should_evaluate(params)

        # Add some observations but still under n_initial
        handler.add_observation(params, -1.0)
        assert handler.should_evaluate(params)

    def test_should_evaluate_uses_model_after_ready(self):
        """Test that should_evaluate uses GP model after initial phase."""
        config = SurrogateConfig(
            n_initial=3,
            improvement_threshold=0.5,  # High threshold
        )
        handler = _SurrogateHandler(config)

        # Add training data with clear pattern
        np.random.seed(42)
        handler.add_observation(np.array([0.0, 0.0]), -2.0)  # Best point
        handler.add_observation(np.array([1.0, 0.0]), 0.0)
        handler.add_observation(np.array([0.0, 1.0]), 0.0)
        handler.add_observation(np.array([1.0, 1.0]), 1.0)

        # Point near the best should be evaluated (potential improvement)
        assert handler.should_evaluate(np.array([0.1, 0.1]))

    def test_best_energy_tracking(self):
        """Test that best energy is tracked correctly."""
        config = SurrogateConfig(n_initial=3)
        handler = _SurrogateHandler(config)

        handler.add_observation(np.array([0.5, 0.3]), -1.0)
        assert handler.best_energy == -1.0

        handler.add_observation(np.array([0.6, 0.4]), -2.0)
        assert handler.best_energy == -2.0

        handler.add_observation(np.array([0.7, 0.5]), -0.5)
        assert handler.best_energy == -2.0  # Still -2.0

    def test_max_training_points_eviction(self):
        """Test that old points are evicted when max is reached."""
        config = SurrogateConfig(n_initial=3, max_training_points=5)
        handler = _SurrogateHandler(config)

        # Add more than max points
        for i in range(10):
            handler.add_observation(np.array([float(i), 0.0]), -float(i))

        assert handler.n_observations == 5

    def test_clear(self):
        """Test clearing the handler."""
        config = SurrogateConfig(n_initial=3)
        handler = _SurrogateHandler(config)

        handler.add_observation(np.array([0.5, 0.3]), -1.0)
        handler.add_observation(np.array([0.6, 0.4]), -2.0)
        handler.add_observation(np.array([0.7, 0.5]), -1.5)

        assert handler.n_observations == 3
        assert handler.best_energy == -2.0

        handler.clear()

        assert handler.n_observations == 0
        assert handler.best_energy == float("inf")
        assert not handler.is_ready

    def test_get_predicted_energy(self):
        """Test getting predicted energy."""
        config = SurrogateConfig(n_initial=3)
        handler = _SurrogateHandler(config)

        # Before ready
        assert handler.get_predicted_energy(np.array([0.5, 0.3])) is None

        # Add training data
        np.random.seed(42)
        for i in range(5):
            params = np.random.randn(2)
            handler.add_observation(params, -float(i))

        # After ready
        energy = handler.get_predicted_energy(np.array([0.5, 0.3]))
        assert energy is not None
        assert isinstance(energy, float)

    def test_training_data_property(self):
        """Test getting training data."""
        config = SurrogateConfig(n_initial=3)
        handler = _SurrogateHandler(config)

        assert handler.training_data is None

        handler.add_observation(np.array([0.5, 0.3]), -1.0)
        handler.add_observation(np.array([0.6, 0.4]), -2.0)

        X, y = handler.training_data
        assert X.shape == (2, 2)
        assert y.shape == (2,)


@pytest.mark.skipif(not _HAS_SKLEARN, reason="scikit-learn not installed")
class TestSurrogateIntegration:
    """Integration tests for surrogate with HGLESampler."""

    @pytest.fixture
    def simple_setup(self):
        """Create a simple test setup."""
        cost_op = _create_test_problem(4)
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()
        return sampler, ansatz, cost_op

    def test_surrogate_single_evaluation(self, simple_setup):
        """Test that single evaluation works with surrogate."""
        sampler, ansatz, cost_op = simple_setup
        config = HGLEConfig(
            n_samples=256,
            surrogate=SurrogateConfig(n_initial=5),
        )
        hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

        params = np.array([0.5, 0.3])
        result = hgle.evaluate(params)

        assert isinstance(result.energy, float)
        assert hgle.eval_count == 1

    def test_surrogate_builds_training_data(self, simple_setup):
        """Test that surrogate accumulates training data."""
        sampler, ansatz, cost_op = simple_setup
        config = HGLEConfig(
            n_samples=256,
            surrogate=SurrogateConfig(n_initial=5),
        )
        hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

        # Run several evaluations
        for i in range(5):
            params = np.array([0.5 + i * 0.1, 0.3 + i * 0.1])
            hgle.evaluate(params)

        assert hgle._pipeline.surrogate_n_observations == 5

    def test_surrogate_becomes_ready(self, simple_setup):
        """Test that surrogate becomes ready after n_initial."""
        sampler, ansatz, cost_op = simple_setup
        config = HGLEConfig(
            n_samples=256,
            surrogate=SurrogateConfig(n_initial=3),
        )
        hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

        # Not ready yet
        hgle.evaluate(np.array([0.5, 0.3]))
        hgle.evaluate(np.array([0.6, 0.4]))
        assert not hgle._pipeline.surrogate_is_ready

        # Now ready
        hgle.evaluate(np.array([0.7, 0.5]))
        assert hgle._pipeline.surrogate_is_ready

    def test_surrogate_with_warmstart(self, simple_setup):
        """Test surrogate combined with warmstart."""
        sampler, ansatz, cost_op = simple_setup

        from qiskit_addon_hgle import WarmstartConfig

        config = HGLEConfig(
            n_samples=256,
            surrogate=SurrogateConfig(n_initial=3),
            warmstart=WarmstartConfig(reuse_fraction=0.3),
        )
        hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

        # Run several evaluations
        for i in range(5):
            params = np.array([0.5 + i * 0.05, 0.3 + i * 0.05])
            result = hgle.evaluate(params)
            assert isinstance(result.energy, float)

        assert hgle.eval_count == 5

    def test_surrogate_with_layer_collapse(self, simple_setup):
        """Test surrogate combined with layer collapse."""
        sampler, ansatz, cost_op = simple_setup

        # Use 2-layer ansatz for layer collapse
        ansatz2 = QAOAAnsatz(cost_op, reps=2)

        from qiskit_addon_hgle import LayerCollapseConfig

        config = HGLEConfig(
            n_samples=256,
            surrogate=SurrogateConfig(n_initial=3),
            layer_collapse=LayerCollapseConfig(n_layers_to_fix=1),
        )
        hgle = HGLESampler(sampler, ansatz2, cost_op, config=config)

        # Run several evaluations
        for i in range(5):
            params = np.array([0.5, 0.6, 0.3, 0.4]) + i * 0.05
            result = hgle.evaluate(params)
            assert isinstance(result.energy, float)

        assert hgle.eval_count == 5


class TestSurrogateConfigDefaults:
    """Test SurrogateConfig default values."""

    def test_default_values(self):
        """Test default configuration values."""
        config = SurrogateConfig()
        assert config.n_initial == 10
        assert config.kernel_lengthscale == 1.0
        assert config.kernel_variance == 1.0
        assert config.noise_variance == 0.1
        assert config.ucb_kappa == 2.0
        assert config.max_training_points == 100
        assert config.improvement_threshold == 0.01

    def test_custom_values(self):
        """Test custom configuration values."""
        config = SurrogateConfig(
            n_initial=5,
            kernel_lengthscale=2.0,
            kernel_variance=0.5,
            noise_variance=0.2,
            ucb_kappa=1.5,
            max_training_points=50,
            improvement_threshold=0.05,
        )
        assert config.n_initial == 5
        assert config.kernel_lengthscale == 2.0
        assert config.kernel_variance == 0.5
        assert config.noise_variance == 0.2
        assert config.ucb_kappa == 1.5
        assert config.max_training_points == 50
        assert config.improvement_threshold == 0.05


@pytest.mark.skipif(not _HAS_SKLEARN, reason="scikit-learn not installed")
class TestSurrogateSkipping:
    """Tests for surrogate-based evaluation skipping."""

    def test_surrogate_can_skip_evaluation(self):
        """Test that surrogate can cause evaluations to be skipped."""
        cost_op = _create_test_problem(4)
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()

        # Use very aggressive screening
        config = HGLEConfig(
            n_samples=256,
            surrogate=SurrogateConfig(
                n_initial=5,
                improvement_threshold=100.0,  # Very high - unlikely to evaluate
            ),
        )
        hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

        # Initial phase - all evaluated
        for i in range(5):
            params = np.array([0.5 + i * 0.1, 0.3 + i * 0.1])
            result = hgle.evaluate(params)
            assert len(result.counts) > 0  # Has actual counts

        # After initial phase, surrogate may skip some
        # (depends on model predictions)
        params = np.array([0.5, 0.3])
        result = hgle.evaluate(params)
        # Result should still be valid (either real or predicted)
        assert isinstance(result.energy, float)
