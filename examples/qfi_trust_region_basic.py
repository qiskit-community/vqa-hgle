#!/usr/bin/env python3
# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""
Example: QFITrustRegion on a Native-Gate Ansatz

QFITrustRegion is a trust-region optimizer that uses the ansatz's Quantum
Fisher Information (QFI) matrix, plus an exact per-axis sinusoid fit, to
shape its trust region. That model assumes every parameter enters the
circuit through exactly one rotation generator (e.g. a layer of per-qubit
RY gates) -- it is NOT compatible with QAOAAnsatz, whose mixer/cost angles
are shared across many gates at once.

This script builds a small MaxCut (and MIS) problem with a native per-qubit
RY ansatz and optimizes it with QFITrustRegion via HGLESampler.

Usage:
    python examples/qfi_trust_region_basic.py
"""

import numpy as np
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import Statevector

from vqa_hgle import HGLEConfig, HGLESampler
from vqa_hgle.qfi_trust_region import QFIConfig, QFITrustRegion
from vqa_hgle.systems import MISSystem
from vqa_hgle.utils import maxcut_operator


def ry_ansatz(n_qubits: int) -> QuantumCircuit:
    """One RY per qubit + a ring of CZ entanglers.

    Each parameter enters through exactly one native rotation gate, which
    is what QFITrustRegion's per-axis sinusoid model requires.
    """
    ansatz = QuantumCircuit(n_qubits)
    thetas = [Parameter(f"theta{i}") for i in range(n_qubits)]
    for i in range(n_qubits):
        ansatz.ry(thetas[i], i)
    for i in range(n_qubits):
        ansatz.cz(i, (i + 1) % n_qubits)
    return ansatz


def true_energy_evaluator(ansatz, cost_op):
    """Exact expectation value at a set of parameters (no sampling noise)."""

    def evaluate(params):
        sv = Statevector(ansatz.assign_parameters(params))
        return sv.expectation_value(cost_op).real

    return evaluate


def run_maxcut_example():
    print("=" * 70)
    print("QFITrustRegion on MaxCut (native RY ansatz)")
    print("=" * 70)

    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]
    n_qubits = 5
    cost_op = maxcut_operator(edges, n_qubits=n_qubits)
    ansatz = ry_ansatz(n_qubits)
    sampler = StatevectorSampler()

    hgle_config = HGLEConfig(n_samples=2048, rank_fraction=1.0)
    hgle = HGLESampler(sampler, ansatz, cost_op, config=hgle_config)

    qfi_config = QFIConfig(max_iterations=30, qfi_method="lincomb_qgt")
    optimizer = QFITrustRegion(hgle, n_params=ansatz.num_parameters, config=qfi_config)

    rng = np.random.default_rng(0)
    x0 = rng.uniform(0, np.pi, ansatz.num_parameters)
    result = optimizer.minimize(x0, track_history=True)

    true_energy = true_energy_evaluator(ansatz, cost_op)

    print(f"Converged: {result.converged}")
    print(f"Iterations: {result.n_iterations}")
    print(f"HGLE-compressed optimal energy: {result.optimal_value:.4f}")
    print(f"True energy at returned parameters: {true_energy(result.optimal_params):.4f}")


def run_mis_example():
    print("\n" + "=" * 70)
    print("QFITrustRegion on MIS (native RY ansatz)")
    print("=" * 70)

    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    n_qubits = 4
    system = MISSystem(n_qubits, edges)
    cost_op = system.get_hamiltonian()
    ansatz = ry_ansatz(n_qubits)
    sampler = StatevectorSampler()

    hgle_config = HGLEConfig(n_samples=2048, rank_fraction=1.0)
    hgle = HGLESampler(sampler, ansatz, cost_op, config=hgle_config)

    qfi_config = QFIConfig(max_iterations=30, qfi_method="lincomb_qgt")
    optimizer = QFITrustRegion(hgle, n_params=ansatz.num_parameters, config=qfi_config)

    rng = np.random.default_rng(1)
    x0 = rng.uniform(0, np.pi, ansatz.num_parameters)
    result = optimizer.minimize(x0, track_history=True)

    true_energy = true_energy_evaluator(ansatz, cost_op)

    print(f"Converged: {result.converged}")
    print(f"Iterations: {result.n_iterations}")
    print(f"HGLE-compressed optimal energy: {result.optimal_value:.4f}")
    print(f"True energy at returned parameters: {true_energy(result.optimal_params):.4f}")


def main():
    run_maxcut_example()
    run_mis_example()

    print("\n" + "=" * 70)
    print("Note: QAOAAnsatz shares its cost/mixer angles across many gates,")
    print("which breaks QFITrustRegion's one-sinusoid-per-axis assumption.")
    print("Use HGLETrustRegion or DFOTrustRegion for QAOA instead.")
    print("=" * 70)


if __name__ == "__main__":
    main()
