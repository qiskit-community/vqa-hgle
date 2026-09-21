# This code is a Qiskit project.
#
# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Transpilation utilities with optional qopt_best_practices integration.

This module provides transpilation utilities for QAOA circuits, with optional
integration with qopt_best_practices for advanced circuit optimization when
running on real hardware.

Features:
    - Automatic detection of qopt_best_practices availability
    - Optimized QAOA ansatz construction (annotated circuits)
    - Hardware-aware transpilation with SWAP strategies
    - Fallback to standard Qiskit transpilation when library unavailable

Example:
    >>> from qiskit_addon_hgle.transpilation import (
    ...     create_qaoa_ansatz,
    ...     create_pass_manager,
    ...     HAS_QOPT_BEST_PRACTICES,
    ... )
    >>>
    >>> # Check if advanced optimization is available
    >>> print(f"Advanced transpilation: {HAS_QOPT_BEST_PRACTICES}")
    >>>
    >>> # Create optimized QAOA ansatz
    >>> ansatz = create_qaoa_ansatz(cost_op, reps=2, optimize=True)
    >>>
    >>> # Create hardware-aware pass manager
    >>> pm = create_pass_manager(backend, num_qubits=5, optimize=True)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler import PassManager, generate_preset_pass_manager

if TYPE_CHECKING:
    from qiskit.providers import Backend


# Check for qopt_best_practices availability
HAS_QOPT_BEST_PRACTICES: bool = False
HAS_ANNOTATED_ANSATZ: bool = False
HAS_TRANSPILATION_PASSES: bool = False

try:
    from qopt_best_practices.circuit_library import annotated_qaoa_ansatz

    HAS_ANNOTATED_ANSATZ = True
    HAS_QOPT_BEST_PRACTICES = True
except ImportError:
    annotated_qaoa_ansatz = None

try:
    from qopt_best_practices.transpilation import (
        AnnotatedCommuting2qGateRouter,
        AnnotatedPrepareCostLayer,
        AnnotatedSwapToFinalMapping,
        SynthesizeAndSimplifyCostLayer,
        UnrollBoxes,
    )

    HAS_TRANSPILATION_PASSES = True
    HAS_QOPT_BEST_PRACTICES = True
except ImportError:
    AnnotatedPrepareCostLayer = None
    AnnotatedCommuting2qGateRouter = None
    AnnotatedSwapToFinalMapping = None
    SynthesizeAndSimplifyCostLayer = None
    UnrollBoxes = None

# Additional Qiskit imports for transpilation
try:
    from qiskit.circuit.library.standard_gates.equivalence_library import (
        StandardEquivalenceLibrary as _sel,
    )
    from qiskit.transpiler.passes import BasisTranslator, UnrollCustomDefinitions
    from qiskit.transpiler.passes.routing.commuting_2q_gate_routing import SwapStrategy
except ImportError:
    _sel = None
    BasisTranslator = None
    UnrollCustomDefinitions = None
    SwapStrategy = None


@dataclass
class TranspilationConfig:
    """Configuration for transpilation.

    Attributes:
        optimization_level: Qiskit optimization level (0-3).
        use_qopt_best_practices: Use qopt_best_practices if available.
        basis_gates: Target basis gates for synthesis.
        swap_strategy: Strategy for SWAP routing ("line", "ring", or None).
    """

    optimization_level: int = 3
    use_qopt_best_practices: bool = True
    basis_gates: list[str] | None = None
    swap_strategy: str | None = "line"

    def __post_init__(self):
        if self.basis_gates is None:
            self.basis_gates = ["x", "cx", "sx", "rz", "id"]


def create_qaoa_ansatz(
    cost_operator: SparsePauliOp,
    reps: int = 1,
    optimize: bool = True,
    measure: bool = True,
) -> QuantumCircuit:
    """Create a QAOA ansatz circuit.

    If qopt_best_practices is available and optimize=True, uses the
    annotated_qaoa_ansatz which is optimized for hardware execution.
    Otherwise, falls back to standard Qiskit qaoa_ansatz.

    Args:
        cost_operator: The cost Hamiltonian as SparsePauliOp.
        reps: Number of QAOA layers (circuit depth p).
        optimize: Use optimized ansatz if available.
        measure: Add measurement gates to the circuit.

    Returns:
        QAOA ansatz circuit with 2*reps parameters.

    Example:
        >>> from qiskit_addon_hgle.utils import maxcut_operator
        >>> cost_op = maxcut_operator([(0,1), (1,2), (2,0)], n_qubits=3)
        >>> ansatz = create_qaoa_ansatz(cost_op, reps=2)
        >>> print(ansatz.num_parameters)
        4
    """
    from qiskit.circuit.library import qaoa_ansatz

    use_annotated = optimize and HAS_ANNOTATED_ANSATZ and annotated_qaoa_ansatz is not None

    if use_annotated:
        circuit = annotated_qaoa_ansatz(cost_operator=cost_operator, reps=reps)
    else:
        circuit = qaoa_ansatz(cost_operator=cost_operator, reps=reps)

    if measure:
        circuit.measure_all()

    return circuit


def create_pass_manager(
    backend: Backend | None = None,
    num_qubits: int | None = None,
    config: TranspilationConfig | None = None,
) -> PassManager:
    """Create a transpilation pass manager with optional qopt_best_practices optimization.

    When qopt_best_practices is available and config.use_qopt_best_practices=True,
    adds specialized passes for QAOA circuit optimization:
    - AnnotatedPrepareCostLayer: Prepares cost layer annotations
    - AnnotatedCommuting2qGateRouter: Efficient routing for commuting gates
    - AnnotatedSwapToFinalMapping: SWAP-based final mapping
    - SynthesizeAndSimplifyCostLayer: Synthesis and simplification

    Args:
        backend: Target backend for transpilation. If None, uses default settings.
        num_qubits: Number of qubits (required for SWAP strategy if no backend).
        config: Transpilation configuration.

    Returns:
        Configured PassManager.

    Example:
        >>> from qiskit_aer import AerSimulator
        >>> backend = AerSimulator()
        >>> pm = create_pass_manager(backend, num_qubits=5)
        >>> transpiled = pm.run(ansatz)
    """
    if config is None:
        config = TranspilationConfig()

    # Determine number of qubits
    if num_qubits is None and backend is not None:
        try:
            num_qubits = backend.num_qubits
        except AttributeError:
            num_qubits = None

    # Create base pass manager
    pm = generate_preset_pass_manager(
        optimization_level=config.optimization_level,
        backend=backend,
    )

    # Add qopt_best_practices passes if available and requested
    should_optimize = (
        config.use_qopt_best_practices
        and HAS_TRANSPILATION_PASSES
        and num_qubits is not None
        and num_qubits > 3
        and SwapStrategy is not None
    )

    if should_optimize:
        # should_optimize includes `num_qubits is not None`, but mypy cannot
        # narrow through the composite boolean.
        assert num_qubits is not None
        pm = _add_qopt_passes(pm, num_qubits, backend, config)

    return pm


def _add_qopt_passes(
    pm: PassManager,
    num_qubits: int,
    backend: Backend | None,
    config: TranspilationConfig,
) -> PassManager:
    """Add qopt_best_practices passes to the pass manager."""
    # Create SWAP strategy based on topology
    if config.swap_strategy == "line":
        swap_strategy = SwapStrategy.from_line(list(range(num_qubits)))
        edge_coloring = {(i, i + 1): (i + 1) % 2 for i in range(num_qubits - 1)}
    elif config.swap_strategy == "ring":
        swap_strategy = SwapStrategy.from_line(list(range(num_qubits)))
        edge_coloring = {(i, (i + 1) % num_qubits): i % 2 for i in range(num_qubits)}
    else:
        return pm

    # Get basis gates from backend or config
    if backend is not None and hasattr(backend, "operation_names"):
        target_basis = backend.operation_names
    else:
        target_basis = config.basis_gates

    # Create pre-init passes for QAOA optimization
    pre_init = PassManager(
        [
            AnnotatedPrepareCostLayer(),
            AnnotatedCommuting2qGateRouter(swap_strategy, edge_coloring),
            AnnotatedSwapToFinalMapping(),
            SynthesizeAndSimplifyCostLayer(basis_gates=config.basis_gates),
            UnrollBoxes(),
        ]
    )

    # Create post-init passes for basis translation
    if _sel is not None and BasisTranslator is not None:
        post_init = PassManager(
            [
                UnrollCustomDefinitions(_sel, basis_gates=target_basis, min_qubits=3),
                BasisTranslator(_sel, target_basis=target_basis, min_qubits=3),
            ]
        )
        pm.post_init = post_init

    pm.pre_init = pre_init
    return pm


def transpile_qaoa_circuit(
    circuit: QuantumCircuit,
    backend: Backend | None = None,
    config: TranspilationConfig | None = None,
) -> QuantumCircuit:
    """Transpile a QAOA circuit with optional qopt_best_practices optimization.

    Convenience function that creates a pass manager and transpiles the circuit.

    Args:
        circuit: The QAOA circuit to transpile.
        backend: Target backend.
        config: Transpilation configuration.

    Returns:
        Transpiled circuit.

    Example:
        >>> transpiled = transpile_qaoa_circuit(ansatz, backend)
    """
    pm = create_pass_manager(
        backend=backend,
        num_qubits=circuit.num_qubits,
        config=config,
    )
    return pm.run(circuit)


def get_optimization_status() -> dict[str, bool]:
    """Get status of available optimization features.

    Returns:
        Dictionary with availability status of each feature.

    Example:
        >>> status = get_optimization_status()
        >>> print(status)
        {'qopt_best_practices': True, 'annotated_ansatz': True, 'transpilation_passes': True}
    """
    return {
        "qopt_best_practices": HAS_QOPT_BEST_PRACTICES,
        "annotated_ansatz": HAS_ANNOTATED_ANSATZ,
        "transpilation_passes": HAS_TRANSPILATION_PASSES,
    }


__all__ = [
    "HAS_ANNOTATED_ANSATZ",
    "HAS_QOPT_BEST_PRACTICES",
    "HAS_TRANSPILATION_PASSES",
    "TranspilationConfig",
    "create_pass_manager",
    "create_qaoa_ansatz",
    "get_optimization_status",
    "transpile_qaoa_circuit",
]
