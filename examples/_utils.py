"""Shared utilities for HGLE examples.

This module provides helper functions that ensure compatibility across
different Qiskit versions.

Note: Qiskit 2.1+ deprecated the NLocal class family (QAOAAnsatz, EfficientSU2, etc.)
in favor of function-based APIs. However, not all replacement functions are available
yet in all Qiskit versions. These helpers try the new API first, falling back to the
deprecated classes when necessary.
"""

import warnings

# Suppress known Qiskit deprecation warnings for NLocal classes
# These are transitional warnings - replacement APIs may not be available yet
warnings.filterwarnings("ignore", message=".*NLocal.*deprecated.*", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*BlueprintCircuit.*deprecated.*", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*TwoLocal.*deprecated.*", category=DeprecationWarning)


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
    """Create TwoLocal ansatz using the non-deprecated API.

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
        # Use new function API (Qiskit 2.1+)
        from qiskit.circuit.library import two_local
        return two_local(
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
