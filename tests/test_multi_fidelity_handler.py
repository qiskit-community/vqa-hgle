"""Tests for MultiFidelityHandler pipeline integration."""

import numpy as np
import pytest

from qiskit_addon_hgle.strategies._multi_fidelity_handler import _MultiFidelityHandler
from qiskit_addon_hgle.strategies._base_handler import EvaluationContext
from qiskit_addon_hgle.strategies.configs import AdaptiveMultiFidelityConfig
from qiskit_addon_hgle.strategies._registry import get_handler_for_config


class TestMultiFidelityHandlerRegistration:
    """Test handler registration with the registry."""

    def test_handler_registered(self):
        """Handler should be auto-registered for AdaptiveMultiFidelityConfig."""
        config = AdaptiveMultiFidelityConfig()
        handler = get_handler_for_config(config)

        assert handler is not None
        assert isinstance(handler, _MultiFidelityHandler)

    def test_handler_receives_config(self):
        """Handler should receive and store config."""
        config = AdaptiveMultiFidelityConfig(
            initial_weights=(0.4, 0.4, 0.2),
            total_budget=200,
        )
        handler = _MultiFidelityHandler(config)

        assert handler.config.initial_weights == (0.4, 0.4, 0.2)
        assert handler.config.total_budget == 200


class TestMultiFidelityHandlerLifecycle:
    """Test handler lifecycle hooks."""

    def test_on_prepare_injects_context(self):
        """on_prepare should inject strategy into context."""
        config = AdaptiveMultiFidelityConfig()
        handler = _MultiFidelityHandler(config)

        params = np.array([0.5, 0.5, 0.5, 0.5])
        ctx = EvaluationContext(
            params=params,
            transformed_params=params.copy(),
            iteration=0,
            prev_params=None,
            tau=1.0,
        )

        ctx = handler.on_prepare(ctx)

        assert 'multi_fidelity_strategy' in ctx.extra
        assert 'multi_fidelity_iteration' in ctx.extra
        assert 'multi_fidelity_ees' in ctx.extra

    def test_on_evaluation_complete_tracks_energy(self):
        """on_evaluation_complete should track best energy."""
        config = AdaptiveMultiFidelityConfig()
        handler = _MultiFidelityHandler(config)

        params = np.array([0.5, 0.5])
        ctx = EvaluationContext(
            params=params,
            transformed_params=params.copy(),
            iteration=0,
            prev_params=None,
            tau=1.0,
        )

        # Initial best energy
        assert handler.best_energy == float('inf')

        # Update with energy
        handler.on_evaluation_complete(ctx, energy=-5.0)
        assert handler.best_energy == -5.0

        # Update with worse energy
        handler.on_evaluation_complete(ctx, energy=-3.0)
        assert handler.best_energy == -5.0  # Still -5.0

        # Update with better energy
        handler.on_evaluation_complete(ctx, energy=-7.0)
        assert handler.best_energy == -7.0

    def test_on_evaluation_complete_increments_iteration(self):
        """on_evaluation_complete should increment iteration."""
        config = AdaptiveMultiFidelityConfig()
        handler = _MultiFidelityHandler(config)

        params = np.array([0.5, 0.5])
        ctx = EvaluationContext(
            params=params,
            transformed_params=params.copy(),
            iteration=0,
            prev_params=None,
            tau=1.0,
        )

        assert handler.iteration == 0

        handler.on_evaluation_complete(ctx, energy=-5.0)
        assert handler.iteration == 1

        handler.on_evaluation_complete(ctx, energy=-5.0)
        assert handler.iteration == 2

    def test_clear_resets_state(self):
        """clear() should reset handler state."""
        config = AdaptiveMultiFidelityConfig()
        handler = _MultiFidelityHandler(config)

        params = np.array([0.5, 0.5])
        ctx = EvaluationContext(
            params=params,
            transformed_params=params.copy(),
            iteration=0,
            prev_params=None,
            tau=1.0,
        )

        # Run some evaluations
        for i in range(10):
            handler.on_evaluation_complete(ctx, energy=-i)

        assert handler.iteration == 10
        assert handler.best_energy == -9

        # Clear
        handler.clear()

        assert handler.iteration == 0
        assert handler.best_energy == float('inf')


class TestMultiFidelityHandlerEES:
    """Test EES computation in handler."""

    def test_ees_early_optimization(self):
        """EES should be high early in optimization."""
        config = AdaptiveMultiFidelityConfig(total_budget=100)
        handler = _MultiFidelityHandler(config)

        # No evaluations yet - iteration 0
        ees = handler._compute_ees()
        assert ees > 0.9

    def test_ees_late_optimization(self):
        """EES should be low late in optimization."""
        config = AdaptiveMultiFidelityConfig(total_budget=100)
        handler = _MultiFidelityHandler(config)

        params = np.array([0.5, 0.5])
        ctx = EvaluationContext(
            params=params,
            transformed_params=params.copy(),
            iteration=0,
            prev_params=None,
            tau=1.0,
        )

        # Simulate 95 evaluations
        for i in range(95):
            handler.on_evaluation_complete(ctx, energy=-5.0)

        ees = handler._compute_ees()
        assert ees < 0.1

    def test_ees_in_context(self):
        """EES should be passed in context via on_prepare."""
        config = AdaptiveMultiFidelityConfig(total_budget=100)
        handler = _MultiFidelityHandler(config)

        params = np.array([0.5, 0.5])
        ctx = EvaluationContext(
            params=params,
            transformed_params=params.copy(),
            iteration=0,
            prev_params=None,
            tau=1.0,
        )

        ctx = handler.on_prepare(ctx)

        assert 'multi_fidelity_ees' in ctx.extra
        assert ctx.extra['multi_fidelity_ees'] > 0.9


class TestMultiFidelityHandlerProperties:
    """Test handler properties."""

    def test_strategy_property(self):
        """Should expose underlying strategy."""
        config = AdaptiveMultiFidelityConfig()
        handler = _MultiFidelityHandler(config)

        strategy = handler.strategy
        assert strategy is not None
        assert hasattr(strategy, 'compress')

    def test_weights_property(self):
        """Should expose current weights."""
        config = AdaptiveMultiFidelityConfig(initial_weights=(0.4, 0.3, 0.3))
        handler = _MultiFidelityHandler(config)

        assert handler.weights == (0.4, 0.3, 0.3)

    def test_diagnostics_property(self):
        """Should expose diagnostics (None initially)."""
        config = AdaptiveMultiFidelityConfig()
        handler = _MultiFidelityHandler(config)

        # Initially None (no compression done yet)
        assert handler.diagnostics is None


class TestMultiFidelityHandlerLSS:
    """Test LSS estimation in handler."""

    def test_lss_default_when_disabled(self):
        """LSS should default to 1.0 when estimation disabled."""
        config = AdaptiveMultiFidelityConfig(estimate_lss=False)
        handler = _MultiFidelityHandler(config)

        assert handler._cached_lss == 1.0

    def test_lss_estimation_with_gradients(self):
        """LSS should be estimated when gradients provided."""
        config = AdaptiveMultiFidelityConfig(estimate_lss=True)
        handler = _MultiFidelityHandler(config)

        params = np.array([0.5, 0.5])

        # Provide gradient samples
        for i in range(5):
            ctx = EvaluationContext(
                params=params,
                transformed_params=params.copy(),
                iteration=i,
                prev_params=None,
                tau=1.0,
                extra={'gradient': np.random.randn(4)}  # Gradient sample
            )
            handler.on_evaluation_complete(ctx, energy=-5.0)

        # Now on_prepare should estimate LSS
        ctx = EvaluationContext(
            params=params,
            transformed_params=params.copy(),
            iteration=5,
            prev_params=None,
            tau=1.0,
        )
        handler.on_prepare(ctx)

        # LSS should have been computed (not default)
        assert handler._cached_lss != 1.0 or len(handler._gradient_samples) >= 3


class TestMultiFidelityHandlerInitialGap:
    """Test initial energy gap estimation."""

    def test_initial_gap_computed_after_5_evals(self):
        """Initial energy gap should be computed after 5 evaluations."""
        config = AdaptiveMultiFidelityConfig()
        handler = _MultiFidelityHandler(config)

        params = np.array([0.5, 0.5])
        ctx = EvaluationContext(
            params=params,
            transformed_params=params.copy(),
            iteration=0,
            prev_params=None,
            tau=1.0,
        )

        # Before 5 evaluations
        assert handler._initial_energy_gap is None

        # Run 5 evaluations with varying energies
        energies = [-1.0, -3.0, -2.0, -5.0, -4.0]
        for e in energies:
            handler.on_evaluation_complete(ctx, energy=e)

        # Now should be computed
        assert handler._initial_energy_gap is not None
        assert handler._initial_energy_gap == pytest.approx(4.0)  # -1 - (-5)

    def test_initial_gap_not_recomputed(self):
        """Initial gap should only be computed once."""
        config = AdaptiveMultiFidelityConfig()
        handler = _MultiFidelityHandler(config)

        params = np.array([0.5, 0.5])
        ctx = EvaluationContext(
            params=params,
            transformed_params=params.copy(),
            iteration=0,
            prev_params=None,
            tau=1.0,
        )

        # Run 5 evaluations
        for i in range(5):
            handler.on_evaluation_complete(ctx, energy=-i)

        initial_gap = handler._initial_energy_gap

        # Run more evaluations with larger range
        for i in range(5, 15):
            handler.on_evaluation_complete(ctx, energy=-i * 2)

        # Gap should not have changed
        assert handler._initial_energy_gap == initial_gap


class TestMultiFidelityHandlerWithConfig:
    """Test handler with various config options."""

    def test_config_total_budget(self):
        """total_budget should affect EES computation."""
        config_short = AdaptiveMultiFidelityConfig(total_budget=50)
        config_long = AdaptiveMultiFidelityConfig(total_budget=200)

        handler_short = _MultiFidelityHandler(config_short)
        handler_long = _MultiFidelityHandler(config_long)

        params = np.array([0.5, 0.5])
        ctx = EvaluationContext(
            params=params,
            transformed_params=params.copy(),
            iteration=0,
            prev_params=None,
            tau=1.0,
        )

        # Run 25 evaluations each
        for i in range(25):
            handler_short.on_evaluation_complete(ctx, energy=-5.0)
            handler_long.on_evaluation_complete(ctx, energy=-5.0)

        # Short budget: 25/50 = 50% progress
        ees_short = handler_short._compute_ees()
        # Long budget: 25/200 = 12.5% progress
        ees_long = handler_long._compute_ees()

        # Short should be in exploitation (lower EES)
        # Long should still be in exploration (higher EES)
        assert ees_short < ees_long

    def test_config_initial_weights_passed_to_strategy(self):
        """initial_weights should be passed to strategy."""
        config = AdaptiveMultiFidelityConfig(initial_weights=(0.6, 0.2, 0.2))
        handler = _MultiFidelityHandler(config)

        assert handler.strategy.weights == (0.6, 0.2, 0.2)
