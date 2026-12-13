# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Shared utilities for HGLE examples.

This module provides helper functions that ensure compatibility across
different Qiskit versions.

Note: Qiskit 2.1+ deprecated the NLocal class family (QAOAAnsatz, EfficientSU2, etc.)
in favor of function-based APIs. However, not all replacement functions are available
yet in all Qiskit versions. These helpers try the new API first, falling back to the
deprecated classes when necessary.
"""

import warnings

import numpy as np
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

# Suppress known Qiskit deprecation warnings for NLocal classes
# These warnings appear when using fallback to old class APIs on older Qiskit versions
warnings.filterwarnings("ignore", message=".*NLocal.*deprecated.*", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*BlueprintCircuit.*deprecated.*", category=DeprecationWarning)


def create_qaoa_ansatz(cost_op, reps):
    """Create QAOA ansatz using the non-deprecated API.

    Qiskit 2.1+ deprecated the QAOAAnsatz class in favor of the qaoa_ansatz function.
    This helper provides compatibility across Qiskit versions.

    Args:
        cost_op: The cost operator (SparsePauliOp).
        reps: Number of QAOA layers (depth).

    Returns:
        A parameterized quantum circuit for QAOA.
    """
    try:
        # Use new function API (Qiskit 2.1+)
        from qiskit.circuit.library import qaoa_ansatz
        return qaoa_ansatz(cost_op, reps=reps)
    except ImportError:
        # Fallback to old class API (Qiskit < 2.1)
        from qiskit.circuit.library import QAOAAnsatz
        return QAOAAnsatz(cost_op, reps=reps)


def classical_relaxation_maxcut(n_qubits, weighted_edges, seed=0):
    """Greedy local-search cut used to warm-start MaxCut QAOA.

    Starts from a fixed assignment and repeatedly flips whichever vertex
    most improves the cut weight, sweeping until no flip improves it.

    Args:
        n_qubits: Number of vertices.
        weighted_edges: Iterable of (i, j, weight) tuples.
        seed: Seed for the initial random assignment.

    Returns:
        NDArray of {0, 1} values, one per vertex.
    """
    rng = np.random.default_rng(seed)
    assignment = rng.integers(0, 2, size=n_qubits).astype(np.float64)

    adjacency = [[] for _ in range(n_qubits)]
    for i, j, w in weighted_edges:
        adjacency[i].append((j, w))
        adjacency[j].append((i, w))

    improved = True
    while improved:
        improved = False
        for v in range(n_qubits):
            gain = sum(
                w if assignment[v] == assignment[u] else -w
                for u, w in adjacency[v]
            )
            if gain > 0:
                assignment[v] = 1.0 - assignment[v]
                improved = True

    return assignment


def classical_relaxation_mis(n_qubits, edges):
    """Greedy minimum-degree independent set used to warm-start MIS QAOA.

    Repeatedly selects the remaining vertex with the smallest residual
    degree, adds it to the independent set, and removes it and its
    neighbors from further consideration.

    Args:
        n_qubits: Number of vertices.
        edges: Iterable of (i, j) tuples.

    Returns:
        NDArray of {0, 1} values, one per vertex (1 = in the independent set).
    """
    neighbors = [set() for _ in range(n_qubits)]
    for i, j in edges:
        neighbors[i].add(j)
        neighbors[j].add(i)

    remaining = set(range(n_qubits))
    assignment = np.zeros(n_qubits, dtype=np.float64)

    while remaining:
        v = min(remaining, key=lambda x: len(neighbors[x] & remaining))
        assignment[v] = 1.0
        remaining.discard(v)
        remaining -= neighbors[v]

    return assignment


def create_warmstart_qaoa_ansatz(cost_op, c, reps, epsilon=0.25):
    """Create a warm-start QAOA ansatz (Egger et al. 2021).

    Biases the initial state per qubit toward a classical approximate
    solution ``c`` and pairs it with the corresponding per-qubit mixer
    ``cos(theta_i) Z_i - sin(theta_i) X_i``, so the biased initial state is
    exactly that mixer's ground state at each qubit (satisfying QAOA's
    annealing-condition requirement).

    Args:
        cost_op: The cost operator (SparsePauliOp).
        c: Per-qubit classical solution values in {0, 1} (array-like).
        reps: Number of QAOA layers (depth).
        epsilon: Bias strength in [0, 0.5]. epsilon=0 biases the initial
            state fully toward c; epsilon=0.5 recovers the standard
            uniform-superposition, X-mixer QAOA ansatz.

    Returns:
        A parameterized quantum circuit for warm-start QAOA.
    """
    c = np.asarray(c, dtype=np.float64)
    n = len(c)
    theta = 2 * np.arcsin(np.sqrt(np.clip((1 - epsilon) * c + epsilon * (1 - c), 0.0, 1.0)))

    initial_state = QuantumCircuit(n)
    for i, th in enumerate(theta):
        initial_state.ry(th, i)

    mixer_list = []
    for i, th in enumerate(theta):
        mixer_list.append(("Z", [i], np.cos(th)))
        mixer_list.append(("X", [i], -np.sin(th)))
    mixer_operator = SparsePauliOp.from_sparse_list(mixer_list, num_qubits=n)

    try:
        from qiskit.circuit.library import qaoa_ansatz
        return qaoa_ansatz(
            cost_op, reps=reps, initial_state=initial_state, mixer_operator=mixer_operator
        )
    except ImportError:
        from qiskit.circuit.library import QAOAAnsatz
        return QAOAAnsatz(
            cost_op, reps=reps, initial_state=initial_state, mixer_operator=mixer_operator
        )


def bias_initial_state(ansatz, c, epsilon=0.25):
    """Prepend a classically-biased initial state onto an arbitrary ansatz.

    Unlike create_warmstart_qaoa_ansatz, this does not pair the biased state
    with a matching mixer Hamiltonian — there is no mixer concept for
    non-QAOA ansätze (efficient_su2, real_amplitudes, two_local), so the
    annealing-condition guarantee from Egger et al. does not apply here.
    This is a simpler "biased starting point" warm-start: it just changes
    where optimization begins, with no theoretical tie to the classical
    solution beyond that.

    Args:
        ansatz: The ansatz circuit to prepend the biased state onto.
        c: Per-qubit classical solution values in {0, 1} (array-like).
        epsilon: Bias strength in [0, 0.5]. epsilon=0 biases the initial
            state fully toward c; epsilon=0.5 recovers a plain |0...0>-start
            ansatz's usual all-zero starting point mapped onto an equal
            superposition-free identity rotation (no bias).

    Returns:
        A new parameterized quantum circuit: biased RY layer + ansatz.
    """
    c = np.asarray(c, dtype=np.float64)
    n = ansatz.num_qubits
    theta = 2 * np.arcsin(np.sqrt(np.clip((1 - epsilon) * c + epsilon * (1 - c), 0.0, 1.0)))

    biased = QuantumCircuit(n)
    for i, th in enumerate(theta):
        biased.ry(th, i)
    biased.compose(ansatz, inplace=True)
    return biased


def create_efficient_su2(n_qubits, reps):
    """Create EfficientSU2 ansatz using the non-deprecated API.

    Qiskit 2.1+ deprecated the EfficientSU2 class in favor of the efficient_su2 function.

    Args:
        n_qubits: Number of qubits.
        reps: Number of repetitions (layers).

    Returns:
        A parameterized quantum circuit.
    """
    try:
        # Use new function API (Qiskit 2.1+)
        from qiskit.circuit.library import efficient_su2
        return efficient_su2(n_qubits, reps=reps)
    except ImportError:
        # Fallback to old class API (Qiskit < 2.1)
        from qiskit.circuit.library import EfficientSU2
        return EfficientSU2(n_qubits, reps=reps)


def create_real_amplitudes(n_qubits, reps):
    """Create RealAmplitudes ansatz using the non-deprecated API.

    Args:
        n_qubits: Number of qubits.
        reps: Number of repetitions (layers).

    Returns:
        A parameterized quantum circuit.
    """
    try:
        # Use new function API (Qiskit 2.1+)
        from qiskit.circuit.library import real_amplitudes
        return real_amplitudes(n_qubits, reps=reps)
    except ImportError:
        # Fallback to old class API (Qiskit < 2.1)
        from qiskit.circuit.library import RealAmplitudes
        return RealAmplitudes(n_qubits, reps=reps)


def create_two_local(n_qubits, rotation_blocks, entanglement_blocks, entanglement, reps):
    """Create TwoLocal-style ansatz using the non-deprecated n_local API.

    Args:
        n_qubits: Number of qubits.
        rotation_blocks: Rotation gate types (e.g., ["ry", "rz"]).
        entanglement_blocks: Entanglement gate type (e.g., "cz").
        entanglement: Entanglement pattern (e.g., "circular", "linear", "full").
        reps: Number of repetitions (layers).

    Returns:
        A parameterized quantum circuit.
    """
    try:
        # Use new n_local function API (Qiskit 2.1+)
        from qiskit.circuit.library import n_local
        return n_local(
            n_qubits,
            rotation_blocks=rotation_blocks,
            entanglement_blocks=entanglement_blocks,
            entanglement=entanglement,
            reps=reps,
        )
    except ImportError:
        # Fallback to old class API (Qiskit < 2.1)
        from qiskit.circuit.library import TwoLocal
        return TwoLocal(
            n_qubits,
            rotation_blocks=rotation_blocks,
            entanglement_blocks=entanglement_blocks,
            entanglement=entanglement,
            reps=reps,
        )
