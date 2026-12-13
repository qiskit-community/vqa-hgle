# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Pytest configuration and fixtures."""

import numpy as np
import pytest
from qiskit.circuit.library import QAOAAnsatz
from qiskit.quantum_info import SparsePauliOp

# Use AerSampler for fast simulation (80,000x faster than StatevectorSampler for QAOA)
try:
    from qiskit_aer.primitives import SamplerV2 as AerSampler

    HAS_AER = True
except ImportError:
    from qiskit.primitives import StatevectorSampler

    HAS_AER = False


# Fixed seed for shot sampling so that tests asserting on optimization
# quality are deterministic rather than flaky across CI runs.
SAMPLER_SEED = 42


def get_fast_sampler(seed=SAMPLER_SEED):
    """Get the fastest available sampler, seeded for reproducibility."""
    if HAS_AER:
        return AerSampler(seed=seed)
    return StatevectorSampler(seed=seed)


def decompose_qaoa_circuit(circuit):
    """Decompose QAOA circuit to basic gates for Aer compatibility.

    QAOAAnsatz contains high-level 'QAOA' instructions that need
    decomposition for AerSimulator. StatevectorSampler handles them
    but is extremely slow due to scipy matrix exponentials.
    """
    decomposed = circuit.decompose().decompose().decompose()
    return decomposed


@pytest.fixture
def rng():
    """Create a reproducible random number generator."""
    return np.random.default_rng(42)


@pytest.fixture
def triangle_cost_op():
    """Create a MaxCut cost operator for a triangle graph."""
    return SparsePauliOp.from_list(
        [
            ("ZZI", 0.5),
            ("ZIZ", 0.5),
            ("IZZ", 0.5),
            ("III", -1.5),  # Offset
        ]
    )


@pytest.fixture
def line_cost_op():
    """Create a MaxCut cost operator for a line graph (3 nodes)."""
    return SparsePauliOp.from_list(
        [
            ("ZZI", 0.5),
            ("IZZ", 0.5),
            ("III", -1.0),
        ]
    )


@pytest.fixture
def fast_sampler():
    """Create the fastest available sampler (AerSampler if available)."""
    return get_fast_sampler()


@pytest.fixture
def statevector_sampler():
    """Create a StatevectorSampler (legacy, slow for QAOA)."""
    from qiskit.primitives import StatevectorSampler

    return StatevectorSampler(seed=SAMPLER_SEED)


@pytest.fixture
def triangle_ansatz(triangle_cost_op):
    """Create a QAOA ansatz for the triangle problem."""
    return QAOAAnsatz(triangle_cost_op, reps=1)


@pytest.fixture
def triangle_ansatz_p2(triangle_cost_op):
    """Create a deeper QAOA ansatz for the triangle problem."""
    return QAOAAnsatz(triangle_cost_op, reps=2)


@pytest.fixture
def random_feature_matrix(rng):
    """Create a random feature matrix."""
    return rng.standard_normal((50, 10))


@pytest.fixture
def random_energies(rng):
    """Create random energy values."""
    return rng.standard_normal(50)


@pytest.fixture
def random_coefficients(rng):
    """Create random Hamiltonian coefficients."""
    return rng.standard_normal(10)


@pytest.fixture
def measurement_counts():
    """Create sample measurement counts."""
    return {
        "000": 100,
        "001": 80,
        "010": 60,
        "011": 40,
        "100": 120,
        "101": 90,
        "110": 70,
        "111": 50,
    }
