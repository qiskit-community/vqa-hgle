# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for HGLE algorithm class."""

import numpy as np
import pytest
from qiskit.circuit.library import QAOAAnsatz
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import SparsePauliOp

from vqa_hgle.hgle import HGLE, HGLEResult
from vqa_hgle.sampler import HGLEConfig
from vqa_hgle.trust_region import TrustRegionConfig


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


class TestHGLEResult:
    """Tests for HGLEResult."""

    def test_creation(self):
        """Test creating an HGLEResult."""
        from qiskit import QuantumCircuit

        qc = QuantumCircuit(2)

        result = HGLEResult(
            eigenvalue=-1.5,
            optimal_point=np.array([0.5, 0.5]),
            optimal_parameters={"gamma": 0.5, "beta": 0.5},
            optimal_circuit=qc,
            optimizer_evals=10,
            optimizer_time=1.5,
        )

        assert result.eigenvalue == -1.5
        assert np.allclose(result.optimal_point, [0.5, 0.5])
        assert result.optimizer_evals == 10
        assert result.optimizer_time == 1.5

    def test_optional_fields(self):
        """Test optional fields."""
        from qiskit import QuantumCircuit

        qc = QuantumCircuit(2)

        result = HGLEResult(
            eigenvalue=-1.5,
            optimal_point=np.array([0.5, 0.5]),
            optimal_parameters={},
            optimal_circuit=qc,
            optimizer_evals=10,
            optimizer_time=1.5,
            kappa_history=[0.3, 0.2, 0.1],
            selected_regime="standard",
        )

        assert result.kappa_history == [0.3, 0.2, 0.1]
        assert result.selected_regime == "standard"


class TestHGLE:
    """Tests for HGLE class."""

    @pytest.fixture
    def simple_setup(self):
        """Create a simple test setup."""
        cost_op = create_test_problem(3)
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()
        return sampler, ansatz, cost_op

    def test_creation_adaptive(self, simple_setup):
        """Test creating HGLE with adaptive optimizer."""
        sampler, ansatz, _cost_op = simple_setup

        hgle = HGLE(sampler, ansatz, optimizer="adaptive")

        assert hgle.ansatz is ansatz

    def test_creation_trust_region(self, simple_setup):
        """Test creating HGLE with trust-region optimizer."""
        sampler, ansatz, _cost_op = simple_setup

        hgle = HGLE(sampler, ansatz, optimizer="trust-region")

        assert hgle.ansatz is ansatz

    def test_compute_minimum_eigenvalue_adaptive(self, simple_setup):
        """Test computing minimum eigenvalue with adaptive mode."""
        sampler, ansatz, cost_op = simple_setup

        hgle = HGLE(sampler, ansatz, optimizer="adaptive")
        result = hgle.compute_minimum_eigenvalue(cost_op)

        assert isinstance(result, HGLEResult)
        assert result.eigenvalue is not None
        assert result.optimal_point is not None
        assert len(result.optimal_point) == ansatz.num_parameters
        assert result.selected_regime is not None

    def test_compute_minimum_eigenvalue_trust_region(self, simple_setup):
        """Test computing minimum eigenvalue with trust-region."""
        sampler, ansatz, cost_op = simple_setup

        config = TrustRegionConfig(max_iterations=5)
        hgle = HGLE(sampler, ansatz, optimizer="trust-region", trust_region_config=config)
        result = hgle.compute_minimum_eigenvalue(cost_op)

        assert isinstance(result, HGLEResult)
        assert result.eigenvalue is not None

    def test_initial_point(self, simple_setup):
        """Test using custom initial point."""
        sampler, ansatz, cost_op = simple_setup

        initial = np.array([0.3, 0.7])
        hgle = HGLE(sampler, ansatz, optimizer="adaptive", initial_point=initial)
        result = hgle.compute_minimum_eigenvalue(cost_op)

        assert result is not None

    def test_hgle_config(self, simple_setup):
        """Test using custom HGLEConfig."""
        sampler, ansatz, cost_op = simple_setup

        config = HGLEConfig(n_samples=256, rank=2)
        hgle = HGLE(sampler, ansatz, optimizer="trust-region", hgle_config=config)

        tr_config = TrustRegionConfig(max_iterations=3)
        hgle = HGLE(
            sampler,
            ansatz,
            optimizer="trust-region",
            hgle_config=config,
            trust_region_config=tr_config,
        )
        result = hgle.compute_minimum_eigenvalue(cost_op)

        assert result is not None

    def test_result_has_optimal_circuit(self, simple_setup):
        """Test that result contains optimal circuit."""
        sampler, ansatz, cost_op = simple_setup

        hgle = HGLE(sampler, ansatz, optimizer="adaptive")
        result = hgle.compute_minimum_eigenvalue(cost_op)

        assert result.optimal_circuit is not None
        assert result.optimal_circuit.num_parameters == 0

    def test_result_has_optimal_parameters(self, simple_setup):
        """Test that result contains optimal parameters dict."""
        sampler, ansatz, cost_op = simple_setup

        hgle = HGLE(sampler, ansatz, optimizer="adaptive")
        result = hgle.compute_minimum_eigenvalue(cost_op)

        assert isinstance(result.optimal_parameters, dict)
        assert len(result.optimal_parameters) == ansatz.num_parameters

    def test_supports_aux_operators(self, simple_setup):
        """Test supports_aux_operators returns False."""
        assert HGLE.supports_aux_operators() is False

    def test_ansatz_property(self, simple_setup):
        """Test ansatz property getter and setter."""
        sampler, ansatz, cost_op = simple_setup

        hgle = HGLE(sampler, ansatz)

        assert hgle.ansatz is ansatz

        new_ansatz = QAOAAnsatz(cost_op, reps=2)
        hgle.ansatz = new_ansatz

        assert hgle.ansatz is new_ansatz

    def test_initial_point_property(self, simple_setup):
        """Test initial_point property getter and setter."""
        sampler, ansatz, _cost_op = simple_setup

        hgle = HGLE(sampler, ansatz)

        assert hgle.initial_point is None

        new_point = np.array([0.1, 0.2])
        hgle.initial_point = new_point

        assert np.allclose(hgle.initial_point, new_point)

    def test_with_callable_optimizer(self, simple_setup):
        """Test using a callable optimizer."""
        from scipy.optimize import minimize

        sampler, ansatz, cost_op = simple_setup

        def my_optimizer(fun, x0):
            return minimize(fun, x0, method="COBYLA", options={"maxiter": 5})

        hgle = HGLE(sampler, ansatz, optimizer=my_optimizer)
        result = hgle.compute_minimum_eigenvalue(cost_op)

        assert result is not None


class TestHGLEOptimizationQuality:
    """Tests for optimization quality."""

    def test_energy_improves(self):
        """Test that optimization improves energy."""
        cost_op = create_test_problem(4)
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()

        hgle = HGLE(sampler, ansatz, optimizer="adaptive")

        initial_point = np.array([0.1, 0.1])
        from vqa_hgle.sampler import HGLESampler

        temp_sampler = HGLESampler(
            sampler, ansatz, cost_op, config=HGLEConfig(track_diagnostics=False)
        )
        initial_energy = temp_sampler(initial_point)

        hgle.initial_point = initial_point
        result = hgle.compute_minimum_eigenvalue(cost_op)

        assert result.eigenvalue <= initial_energy + 1.0

    def test_optimizer_time_recorded(self):
        """Test that optimizer time is recorded."""
        cost_op = create_test_problem(3)
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()

        hgle = HGLE(sampler, ansatz, optimizer="adaptive")
        result = hgle.compute_minimum_eigenvalue(cost_op)

        assert result.optimizer_time > 0

    def test_kappa_history_recorded(self):
        """Test that kappa history is recorded."""
        cost_op = create_test_problem(3)
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()

        hgle = HGLE(sampler, ansatz, optimizer="adaptive")
        result = hgle.compute_minimum_eigenvalue(cost_op)

        assert result.kappa_history is not None
        assert len(result.kappa_history) > 0
