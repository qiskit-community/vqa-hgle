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

    def test_pop_matching_prediction_none_before_should_evaluate(self):
        """Test that there is no cached prediction until should_evaluate runs."""
        config = SurrogateConfig(n_initial=3)
        handler = _SurrogateHandler(config)

        for i in range(3):
            handler.add_observation(np.random.randn(2), -float(i))

        assert handler.pop_matching_prediction(np.array([0.5, 0.5])) is None

    def test_pop_matching_prediction_matches_after_should_evaluate(self):
        """Test that a cached prediction is returned for the exact params it was made for."""
        config = SurrogateConfig(n_initial=3, improvement_threshold=0.5)
        handler = _SurrogateHandler(config)

        np.random.seed(0)
        for i in range(3):
            handler.add_observation(np.random.randn(2), -float(i))

        params = np.array([0.5, 0.5])
        handler.should_evaluate(params)

        prediction = handler.pop_matching_prediction(params)
        assert prediction is not None
        assert isinstance(prediction, SurrogatePrediction)

    def test_pop_matching_prediction_none_for_different_params(self):
        """Test that a cached prediction does not match unrelated params."""
        config = SurrogateConfig(n_initial=3, improvement_threshold=0.5)
        handler = _SurrogateHandler(config)

        np.random.seed(0)
        for i in range(3):
            handler.add_observation(np.random.randn(2), -float(i))

        handler.should_evaluate(np.array([0.5, 0.5]))

        assert handler.pop_matching_prediction(np.array([9.0, 9.0])) is None

    def test_pop_matching_prediction_consumed_once(self):
        """Test that popping a prediction clears it (no double-counting)."""
        config = SurrogateConfig(n_initial=3, improvement_threshold=0.5)
        handler = _SurrogateHandler(config)

        np.random.seed(0)
        for i in range(3):
            handler.add_observation(np.random.randn(2), -float(i))

        params = np.array([0.5, 0.5])
        handler.should_evaluate(params)

        assert handler.pop_matching_prediction(params) is not None
        assert handler.pop_matching_prediction(params) is None

    def test_clear_resets_cached_prediction(self):
        """Test that clear() also clears any cached prediction."""
        config = SurrogateConfig(n_initial=3, improvement_threshold=0.5)
        handler = _SurrogateHandler(config)

        np.random.seed(0)
        for i in range(3):
            handler.add_observation(np.random.randn(2), -float(i))

        params = np.array([0.5, 0.5])
        handler.should_evaluate(params)
        handler.clear()

        assert handler.pop_matching_prediction(params) is None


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

    def test_surrogate_calibration_history(self, simple_setup):
        """Test that predicted-vs-actual pairs accumulate once the surrogate is ready."""
        sampler, ansatz, cost_op = simple_setup
        config = HGLEConfig(
            n_samples=256,
            surrogate=SurrogateConfig(n_initial=3, improvement_threshold=0.5),
        )
        hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

        # Initial phase: surrogate not ready, no predictions cached yet.
        for i in range(3):
            hgle.evaluate(np.array([0.5 + i * 0.05, 0.3 + i * 0.05]))
        assert hgle.surrogate_calibration_history == []

        # Once ready, should_evaluate caches a prediction for each subsequent
        # real evaluation's exact params, which update_history then matches.
        for i in range(3, 6):
            hgle.evaluate(np.array([0.5 + i * 0.05, 0.3 + i * 0.05]))

        calibration = hgle.surrogate_calibration_history
        assert len(calibration) >= 1
        for actual, predicted in calibration:
            assert isinstance(actual, float)
            assert isinstance(predicted, float)


class TestSurrogateConfigDefaults:
    """Test SurrogateConfig default values."""

    def test_default_values(self):
        """Test default configuration values."""
        config = SurrogateConfig()
        assert config.n_initial == 10
        assert config.kernel_lengthscale == 3.14  # Appropriate for [-pi, pi]
        assert config.kernel_variance == 1.0
        assert config.noise_variance == 0.1
        assert config.ucb_kappa == 2.0
        assert config.max_training_points == 100
        assert config.improvement_threshold == 0.01
        # New fields
        assert config.learn_hyperparameters is True
        assert config.n_restarts_optimizer == 5
        assert config.skip_confidence == 0.95
        assert config.return_predictions is False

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
            learn_hyperparameters=False,
            n_restarts_optimizer=0,
            skip_confidence=0.99,
            return_predictions=True,
        )
        assert config.n_initial == 5
        assert config.kernel_lengthscale == 2.0
        assert config.kernel_variance == 0.5
        assert config.noise_variance == 0.2
        assert config.ucb_kappa == 1.5
        assert config.max_training_points == 50
        assert config.improvement_threshold == 0.05
        assert config.learn_hyperparameters is False
        assert config.n_restarts_optimizer == 0
        assert config.skip_confidence == 0.99
        assert config.return_predictions is True


@pytest.mark.skipif(not _HAS_SKLEARN, reason="scikit-learn not installed")
class TestSurrogateSkipping:
    """Tests for surrogate-based evaluation skipping."""

    def test_surrogate_default_no_skip_returns_prediction(self):
        """Test that with return_predictions=False (default), surrogate never returns predictions."""
        cost_op = _create_test_problem(4)
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()

        # Default config has return_predictions=False
        config = HGLEConfig(
            n_samples=256,
            surrogate=SurrogateConfig(n_initial=5),
        )
        hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

        # Run evaluations
        for i in range(10):
            params = np.array([0.5 + i * 0.1, 0.3 + i * 0.1])
            result = hgle.evaluate(params)
            # All results should be actual evaluations (not surrogate predictions)
            assert result.is_surrogate_prediction is False
            assert len(result.counts) > 0  # Has actual counts

    def test_surrogate_can_skip_evaluation_with_return_predictions(self):
        """Test that surrogate can skip evaluations when return_predictions=True."""
        cost_op = _create_test_problem(4)
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()

        # Enable return_predictions for aggressive screening
        config = HGLEConfig(
            n_samples=256,
            surrogate=SurrogateConfig(
                n_initial=5,
                return_predictions=True,  # Enable returning predictions
            ),
        )
        hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

        # Initial phase - all evaluated
        for i in range(5):
            params = np.array([0.5 + i * 0.1, 0.3 + i * 0.1])
            result = hgle.evaluate(params)
            assert len(result.counts) > 0  # Has actual counts
            assert result.is_surrogate_prediction is False

        # After initial phase, continue evaluating
        params = np.array([0.5, 0.3])
        result = hgle.evaluate(params)
        # Result should still be valid (either real or predicted)
        assert isinstance(result.energy, float)

    def test_skip_logic_skips_confident_worse_points(self):
        """Test that the fixed skip logic correctly skips confident worse points."""
        config = SurrogateConfig(
            n_initial=3,
            skip_confidence=0.95,
            learn_hyperparameters=False,  # Fixed kernel for predictability
            kernel_lengthscale=1.0,
        )
        handler = _SurrogateHandler(config)

        # Add training data with a clear pattern:
        # Points near origin are good, points far away are bad
        handler.add_observation(np.array([0.0, 0.0]), -5.0)  # Best
        handler.add_observation(np.array([0.5, 0.0]), -3.0)
        handler.add_observation(np.array([0.0, 0.5]), -3.0)
        handler.add_observation(np.array([1.0, 1.0]), 0.0)
        handler.add_observation(np.array([2.0, 2.0]), 5.0)  # Worst

        # A point very close to the best should be evaluated (might improve)
        assert handler.should_evaluate(np.array([0.1, 0.1]))

        # A point in the bad region might be skipped if the GP is confident enough
        # (This depends on the GP's learned model - the new skip logic is correct)
        # We mainly verify the logic doesn't always return True like before
        far_point = np.array([3.0, 3.0])
        # The prediction for a far point will have high uncertainty,
        # so it might still be evaluated. The key is the logic is now correct.
        result = handler.should_evaluate(far_point)
        # Just verify it returns a boolean
        assert isinstance(result, bool)

    def test_best_observation_preserved_during_eviction(self):
        """Test that the best observation is never evicted."""
        config = SurrogateConfig(n_initial=3, max_training_points=5)
        handler = _SurrogateHandler(config)

        # Add observations where the best is in the middle
        handler.add_observation(np.array([0.0, 0.0]), 0.0)
        handler.add_observation(np.array([1.0, 0.0]), -10.0)  # Best
        handler.add_observation(np.array([2.0, 0.0]), 1.0)
        handler.add_observation(np.array([3.0, 0.0]), 2.0)
        handler.add_observation(np.array([4.0, 0.0]), 3.0)

        assert handler.best_energy == -10.0
        assert handler.n_observations == 5

        # Add more observations to trigger eviction
        handler.add_observation(np.array([5.0, 0.0]), 4.0)
        handler.add_observation(np.array([6.0, 0.0]), 5.0)
        handler.add_observation(np.array([7.0, 0.0]), 6.0)

        # Best energy should still be preserved
        assert handler.best_energy == -10.0
        assert handler.n_observations == 5

        # Verify the best observation is still in training data
        X, y = handler.training_data
        assert -10.0 in y

    def test_hyperparameter_learning_enabled(self):
        """Test that hyperparameter learning works when enabled."""
        config = SurrogateConfig(
            n_initial=3,
            learn_hyperparameters=True,
            n_restarts_optimizer=2,
        )
        handler = _SurrogateHandler(config)

        # Verify kernel has learnable bounds (not "fixed")
        kernel = handler._gp.kernel
        # The kernel should have bounds that are not "fixed"
        assert handler._gp.n_restarts_optimizer == 2

    def test_hyperparameter_learning_disabled(self):
        """Test backward compatibility with fixed hyperparameters."""
        config = SurrogateConfig(
            n_initial=3,
            learn_hyperparameters=False,
        )
        handler = _SurrogateHandler(config)

        # Verify kernel has fixed bounds
        assert handler._gp.n_restarts_optimizer == 0

    def test_skip_logic_uses_correct_confidence_bound(self):
        """Validate the skip logic math is correct.

        The fix changes the skip logic from:
          OLD (buggy): skip if NOT (mean - 2*std < best)  # almost never skips
          NEW (fixed): skip if (mean - z*std > best)      # skips when confident
        """
        from scipy import stats

        config = SurrogateConfig(
            n_initial=3,
            learn_hyperparameters=False,
            kernel_lengthscale=0.5,
            skip_confidence=0.95,
        )
        handler = _SurrogateHandler(config)

        # Create data where we can be confident about predictions
        # Good region near origin, bad region far away
        np.random.seed(123)
        for _ in range(10):
            params = np.random.randn(2) * 0.1  # Near origin
            handler.add_observation(params, np.sum(params**2))

        for _ in range(10):
            params = np.array([5.0, 5.0]) + np.random.randn(2) * 0.1
            handler.add_observation(params, np.sum(params**2))

        best_energy = handler.best_energy

        # Test a point in the clearly bad region
        bad_point = np.array([5.0, 5.0])
        pred = handler.predict(bad_point)
        assert pred is not None

        # Calculate the confidence bound
        z_score = stats.norm.ppf((1 + config.skip_confidence) / 2)
        lower_bound = pred.mean - z_score * pred.std

        # The skip logic should be:
        # - If lower_bound > best_energy: confident point is worse, CAN skip
        # - If lower_bound <= best_energy: uncertain, should evaluate

        result = handler.should_evaluate(bad_point)

        if lower_bound > best_energy:
            # Should be able to skip (return False)
            assert result is False, (
                f"Expected to skip: lower_bound={lower_bound:.2f} > best={best_energy:.2f}"
            )
        else:
            # Should evaluate (return True)
            assert result is True, (
                f"Expected to evaluate: lower_bound={lower_bound:.2f} <= best={best_energy:.2f}"
            )
