"""Tests for AdaptiveHGLE."""

import warnings

import numpy as np
import pytest
from qiskit.circuit.library import QAOAAnsatz
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import SparsePauliOp

from qiskit_addon_hgle.adaptive import AdaptiveConfig, AdaptiveHGLE


def create_test_problem(n_qubits: int = 3):
    """Create a simple test MaxCut problem."""
    pauli_list = []
    for i in range(n_qubits - 1):
        pauli_str = ["I"] * n_qubits
        pauli_str[n_qubits - 1 - i] = "Z"
        pauli_str[n_qubits - 2 - i] = "Z"
        pauli_list.append(("".join(pauli_str), 0.5))

    cost_op = SparsePauliOp.from_list(pauli_list)
    return cost_op


class TestAdaptiveConfig:
    """Tests for AdaptiveConfig."""

    def test_default_values(self):
        """Test default configuration values."""
        config = AdaptiveConfig()

        assert config.threshold_standard == 0.5
        assert config.threshold_tuned == 0.35
        assert config.threshold_aggressive == 0.25
        assert config.n_pilot_samples == 512

    def test_custom_values(self):
        """Test custom configuration values."""
        config = AdaptiveConfig(
            threshold_standard=0.6,
            n_pilot_samples=1024,
        )

        assert config.threshold_standard == 0.6
        assert config.n_pilot_samples == 1024


class TestAdaptiveHGLE:
    """Tests for AdaptiveHGLE class."""

    @pytest.fixture
    def simple_setup(self):
        """Create a simple test setup."""
        cost_op = create_test_problem(3)
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()
        return sampler, ansatz, cost_op

    def test_creation(self, simple_setup):
        """Test creating an AdaptiveHGLE."""
        sampler, ansatz, cost_op = simple_setup

        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op)

        assert not adaptive.is_initialized
        assert adaptive.pilot_diagnostics is None
        assert adaptive.selected_regime is None

    def test_auto_initialization(self, simple_setup):
        """Test that first call triggers initialization."""
        sampler, ansatz, cost_op = simple_setup
        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op)

        params = np.array([0.5, 0.5])
        adaptive(params)

        assert adaptive.is_initialized
        assert adaptive.pilot_diagnostics is not None
        assert adaptive.selected_regime is not None

    def test_regime_selection(self, simple_setup):
        """Test that a regime is selected."""
        sampler, ansatz, cost_op = simple_setup
        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op)

        params = np.array([0.5, 0.5])
        adaptive(params)

        assert adaptive.selected_regime in ["standard", "tuned", "aggressive", "alternative"]

    def test_callable_interface(self, simple_setup):
        """Test using AdaptiveHGLE as a callable."""
        sampler, ansatz, cost_op = simple_setup
        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op)

        params = np.array([0.5, 0.5])
        energy = adaptive(params)

        assert isinstance(energy, float)

    def test_evaluate_method(self, simple_setup):
        """Test the evaluate method."""
        sampler, ansatz, cost_op = simple_setup
        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op)

        params = np.array([0.5, 0.5])
        result = adaptive.evaluate(params)

        assert result is not None
        assert hasattr(result, "energy")

    def test_reset(self, simple_setup):
        """Test resetting AdaptiveHGLE."""
        sampler, ansatz, cost_op = simple_setup
        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op)

        adaptive(np.array([0.5, 0.5]))
        assert adaptive.is_initialized

        adaptive.reset()

        assert not adaptive.is_initialized
        assert adaptive.pilot_diagnostics is None
        assert adaptive.selected_regime is None

    def test_eval_count(self, simple_setup):
        """Test evaluation counting."""
        sampler, ansatz, cost_op = simple_setup
        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op)

        adaptive(np.array([0.5, 0.5]))
        adaptive(np.array([0.7, 0.7]))

        assert adaptive.eval_count == 2

    def test_history(self, simple_setup):
        """Test history tracking."""
        sampler, ansatz, cost_op = simple_setup
        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op)

        adaptive(np.array([0.5, 0.5]))
        adaptive(np.array([0.7, 0.7]))

        assert len(adaptive.history) == 2

    def test_config_property(self, simple_setup):
        """Test config property."""
        sampler, ansatz, cost_op = simple_setup
        config = AdaptiveConfig(n_pilot_samples=256)
        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op, config=config)

        assert adaptive.config.n_pilot_samples == 256

    def test_hgle_sampler_created(self, simple_setup):
        """Test that HGLESampler is created after initialization."""
        sampler, ansatz, cost_op = simple_setup
        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op)

        assert adaptive.hgle_sampler is None

        adaptive(np.array([0.5, 0.5]))

        assert adaptive.hgle_sampler is not None


class TestAdaptiveHGLEWithOptimizer:
    """Tests for using AdaptiveHGLE with scipy optimizer."""

    def test_with_cobyla(self):
        """Test using AdaptiveHGLE with COBYLA optimizer."""
        from scipy.optimize import minimize

        cost_op = create_test_problem(3)
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()

        adaptive = AdaptiveHGLE(
            sampler,
            ansatz,
            cost_op,
            config=AdaptiveConfig(n_pilot_samples=256),
        )

        x0 = np.array([0.5, 0.5])
        result = minimize(adaptive, x0, method="COBYLA", options={"maxiter": 10})

        assert result.x is not None
        assert adaptive.is_initialized
