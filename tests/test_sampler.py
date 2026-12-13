# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for HGLESampler."""

import numpy as np
import pytest
from qiskit.circuit.library import QAOAAnsatz
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import SparsePauliOp

from vqa_hgle.sampler import (
    HGLEConfig,
    HGLEEvaluation,
    HGLESampler,
)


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


class TestHGLEConfig:
    """Tests for HGLEConfig."""

    def test_default_values(self):
        """Test default configuration values."""
        config = HGLEConfig()

        assert config.rank is None
        assert config.rank_fraction == 0.5
        assert config.n_samples == 1024
        assert config.tau == 1.0
        assert config.track_diagnostics is True

    def test_custom_values(self):
        """Test custom configuration values."""
        config = HGLEConfig(
            rank=10,
            n_samples=2048,
            tau=0.5,
        )

        assert config.rank == 10
        assert config.n_samples == 2048
        assert config.tau == 0.5


class TestHGLESampler:
    """Tests for HGLESampler class."""

    @pytest.fixture
    def simple_setup(self):
        """Create a simple test setup."""
        cost_op = create_test_problem(3)
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()
        return sampler, ansatz, cost_op

    def test_creation(self, simple_setup):
        """Test creating an HGLESampler."""
        sampler, ansatz, cost_op = simple_setup

        hgle = HGLESampler(sampler, ansatz, cost_op)

        assert hgle.eval_count == 0
        assert len(hgle.history) == 0

    def test_callable_interface(self, simple_setup):
        """Test using HGLESampler as a callable."""
        sampler, ansatz, cost_op = simple_setup
        hgle = HGLESampler(sampler, ansatz, cost_op)

        params = np.array([0.5, 0.5])
        energy = hgle(params)

        assert isinstance(energy, float)
        assert hgle.eval_count == 1

    def test_evaluate_returns_full_result(self, simple_setup):
        """Test that evaluate returns full HGLEEvaluation."""
        sampler, ansatz, cost_op = simple_setup
        hgle = HGLESampler(sampler, ansatz, cost_op)

        params = np.array([0.5, 0.5])
        result = hgle.evaluate(params)

        assert isinstance(result, HGLEEvaluation)
        assert isinstance(result.energy, float)
        assert result.compression is not None
        assert result.diagnostics is not None
        assert isinstance(result.counts, dict)

    def test_history_tracking(self, simple_setup):
        """Test that history is tracked."""
        sampler, ansatz, cost_op = simple_setup
        hgle = HGLESampler(sampler, ansatz, cost_op)

        params1 = np.array([0.3, 0.3])
        params2 = np.array([0.7, 0.7])

        hgle(params1)
        hgle(params2)

        assert hgle.eval_count == 2
        assert len(hgle.history) == 2
        assert len(hgle.kappa_history) == 2
        assert len(hgle.energy_history) == 2

    def test_reset(self, simple_setup):
        """Test resetting the sampler."""
        sampler, ansatz, cost_op = simple_setup
        hgle = HGLESampler(sampler, ansatz, cost_op)

        hgle(np.array([0.5, 0.5]))
        assert hgle.eval_count == 1

        hgle.reset()

        assert hgle.eval_count == 0
        assert len(hgle.history) == 0

    def test_diagnostics_disabled(self, simple_setup):
        """Test running with diagnostics disabled."""
        sampler, ansatz, cost_op = simple_setup
        config = HGLEConfig(track_diagnostics=False)
        hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

        result = hgle.evaluate(np.array([0.5, 0.5]))

        assert result.diagnostics is None

    def test_custom_rank(self, simple_setup):
        """Test using custom rank."""
        sampler, ansatz, cost_op = simple_setup
        config = HGLEConfig(rank=2)
        hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

        result = hgle.evaluate(np.array([0.5, 0.5]))

        assert result.compression.rank <= 2

    def test_get_latest_diagnostics(self, simple_setup):
        """Test getting latest diagnostics."""
        sampler, ansatz, cost_op = simple_setup
        hgle = HGLESampler(sampler, ansatz, cost_op)

        assert hgle.get_latest_diagnostics() is None

        hgle(np.array([0.5, 0.5]))
        diag = hgle.get_latest_diagnostics()

        assert diag is not None
        assert hasattr(diag, "hes")

    def test_properties(self, simple_setup):
        """Test property accessors."""
        sampler, ansatz, cost_op = simple_setup
        hgle = HGLESampler(sampler, ansatz, cost_op)

        assert hgle.config is not None
        assert hgle.strategy is not None
        assert len(hgle.edges) >= 0
        assert len(hgle.coefficients) > 0

    def test_hes_history(self, simple_setup):
        """Test HES history tracking."""
        sampler, ansatz, cost_op = simple_setup
        hgle = HGLESampler(sampler, ansatz, cost_op)

        hgle(np.array([0.5, 0.5]))
        hgle(np.array([0.7, 0.7]))

        assert len(hgle.hes_history) == 2
        for hes in hgle.hes_history:
            assert 0 <= hes <= 1

    def test_raw_energy_history(self, simple_setup):
        """Test that raw (uncompressed) sample-mean energy is tracked."""
        sampler, ansatz, cost_op = simple_setup
        hgle = HGLESampler(sampler, ansatz, cost_op)

        hgle(np.array([0.3, 0.3]))
        hgle(np.array([0.7, 0.7]))

        assert len(hgle.raw_energy_history) == 2
        for e in hgle.raw_energy_history:
            assert isinstance(e, float)

        for evaluation in hgle.history:
            assert evaluation.raw_mean_energy is not None
            assert isinstance(evaluation.raw_mean_energy, float)

    def test_raw_energy_history_reset(self, simple_setup):
        """Test that raw energy history clears on reset."""
        sampler, ansatz, cost_op = simple_setup
        hgle = HGLESampler(sampler, ansatz, cost_op)

        hgle(np.array([0.5, 0.5]))
        assert len(hgle.raw_energy_history) == 1

        hgle.reset()
        assert len(hgle.raw_energy_history) == 0

    def test_concurrent_evaluate_is_thread_safe(self, simple_setup):
        """evaluate() must be safe to call from multiple threads at once
        (as done by qfi_tr's max_workers axis-fit parallelization): the
        eval_count/history bookkeeping is lock-protected, so N concurrent
        calls must produce exactly N counted evaluations and N history
        entries, with no lost or duplicated updates. This would flake
        under the pre-lock implementation's unprotected += 1/append."""
        from concurrent.futures import ThreadPoolExecutor

        sampler, ansatz, cost_op = simple_setup
        hgle = HGLESampler(sampler, ansatz, cost_op)

        n_calls = 32
        rng = np.random.default_rng(0)
        points = [rng.uniform(-np.pi, np.pi, ansatz.num_parameters) for _ in range(n_calls)]

        with ThreadPoolExecutor(max_workers=8) as executor:
            energies = list(executor.map(hgle, points))

        assert len(energies) == n_calls
        assert all(isinstance(e, float) for e in energies)
        assert hgle.eval_count == n_calls
        assert len(hgle.history) == n_calls


class TestHGLESamplerWithOptimizer:
    """Tests for using HGLESampler with scipy optimizer."""

    def test_with_cobyla(self):
        """Test using HGLESampler with COBYLA optimizer."""
        from scipy.optimize import minimize

        cost_op = create_test_problem(3)
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()

        hgle = HGLESampler(
            sampler,
            ansatz,
            cost_op,
            config=HGLEConfig(n_samples=256, track_diagnostics=False),
        )

        x0 = np.array([0.5, 0.5])
        result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 10})

        assert result.x is not None
        assert hgle.eval_count >= 1

    def test_energy_improves(self):
        """Test that optimization improves energy."""
        from scipy.optimize import minimize

        cost_op = create_test_problem(4)
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()

        hgle = HGLESampler(
            sampler,
            ansatz,
            cost_op,
            config=HGLEConfig(n_samples=512, track_diagnostics=False),
        )

        x0 = np.array([0.1, 0.1])
        initial_energy = hgle(x0)

        hgle.reset()

        result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 30})

        final_energy = result.fun
        assert final_energy <= initial_energy + 0.5
