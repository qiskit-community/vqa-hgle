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
Example: Using HGLE with Different VQE Ansatz Types

This script demonstrates that HGLE is ansatz-agnostic and works with
various parameterized quantum circuits, not just QAOAAnsatz.

Supported ansatz types:
- EfficientSU2: Hardware-efficient ansatz with RY/RZ rotations
- TwoLocal: Customizable rotation and entanglement layers
- RealAmplitudes: Ansatz with only real amplitudes (RY + CX)
- Custom circuits: Any user-defined parameterized circuit

Note: The Hamiltonian must be Ising (Z and ZZ terms only) for the
current HGLE implementation.

Usage:
    python examples/vqe_ansatz_examples.py
"""

import numpy as np
from scipy.optimize import minimize

from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import SparsePauliOp

from _utils import create_efficient_su2, create_real_amplitudes, create_two_local

from vqa_hgle import HGLE, AdaptiveHGLE, HGLEConfig, HGLESampler


def create_ising_hamiltonian(n_qubits: int, J: float = 1.0, h: float = 0.5) -> SparsePauliOp:
    """Create an Ising Hamiltonian: H = -J Σ Z_i Z_{i+1} - h Σ Z_i

    This is a standard test Hamiltonian for VQE that HGLE can handle.
    """
    pauli_list = []

    # ZZ coupling terms
    for i in range(n_qubits - 1):
        z_str = ["I"] * n_qubits
        z_str[i] = "Z"
        z_str[i + 1] = "Z"
        pauli_str = "".join(reversed(z_str))
        pauli_list.append((pauli_str, -J))

    # Z local field terms
    for i in range(n_qubits):
        z_str = ["I"] * n_qubits
        z_str[i] = "Z"
        pauli_str = "".join(reversed(z_str))
        pauli_list.append((pauli_str, -h))

    return SparsePauliOp.from_list(pauli_list).simplify()


def example_efficientsu2():
    """Example: HGLE with EfficientSU2 ansatz.

    EfficientSU2 is a hardware-efficient ansatz that uses:
    - Single-qubit RY and RZ rotations
    - CX entanglement gates
    - Linear entanglement pattern by default
    """
    print("\n" + "=" * 60)
    print("Example: EfficientSU2 Ansatz")
    print("=" * 60)

    n_qubits = 4
    cost_op = create_ising_hamiltonian(n_qubits)

    # EfficientSU2 with 2 repetitions
    ansatz = create_efficient_su2(n_qubits, reps=2)
    print(f"Ansatz: EfficientSU2")
    print(f"Qubits: {n_qubits}")
    print(f"Parameters: {ansatz.num_parameters}")
    print(f"Circuit depth: {ansatz.decompose().depth()}")

    # Create sampler and HGLE
    sampler = StatevectorSampler()
    hgle = HGLESampler(
        sampler,
        ansatz,
        cost_op,
        config=HGLEConfig(n_samples=1024, rank=6, track_diagnostics=True),
    )

    # Optimize
    np.random.seed(42)
    x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

    print(f"\nOptimizing with COBYLA...")
    result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 100})

    print(f"\nResults:")
    print(f"  Final energy: {result.fun:.4f}")
    print(f"  Evaluations: {hgle.eval_count}")
    print(f"  Final κ_r: {hgle.kappa_history[-1]:.4f}")

    if hgle.hes_history:
        print(f"  Final HES: {hgle.hes_history[-1]:.3f}")

    return result.fun


def example_twolocal():
    """Example: HGLE with TwoLocal ansatz.

    TwoLocal is a highly customizable ansatz where you can specify:
    - Rotation gates (ry, rz, rx, etc.)
    - Entanglement gates (cx, cz, etc.)
    - Entanglement pattern (linear, circular, full, etc.)
    """
    print("\n" + "=" * 60)
    print("Example: TwoLocal Ansatz")
    print("=" * 60)

    n_qubits = 4
    cost_op = create_ising_hamiltonian(n_qubits)

    # TwoLocal with RY rotations and CZ entanglement
    ansatz = create_two_local(
        n_qubits,
        rotation_blocks=["ry", "rz"],
        entanglement_blocks="cz",
        entanglement="circular",  # circular entanglement pattern
        reps=2,
    )
    print(f"Ansatz: TwoLocal")
    print(f"Rotations: RY, RZ")
    print(f"Entanglement: CZ (circular)")
    print(f"Parameters: {ansatz.num_parameters}")

    sampler = StatevectorSampler()
    hgle = HGLESampler(
        sampler,
        ansatz,
        cost_op,
        config=HGLEConfig(n_samples=1024, rank=6),
    )

    np.random.seed(42)
    x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

    print(f"\nOptimizing with COBYLA...")
    result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 100})

    print(f"\nResults:")
    print(f"  Final energy: {result.fun:.4f}")
    print(f"  Evaluations: {hgle.eval_count}")

    return result.fun


def example_realamplitudes():
    """Example: HGLE with RealAmplitudes ansatz.

    RealAmplitudes uses only RY rotations, producing states with
    real amplitudes only. This is useful for problems where the
    ground state is known to be real.
    """
    print("\n" + "=" * 60)
    print("Example: RealAmplitudes Ansatz")
    print("=" * 60)

    n_qubits = 4
    cost_op = create_ising_hamiltonian(n_qubits)

    # RealAmplitudes with linear entanglement
    ansatz = create_real_amplitudes(n_qubits, reps=2)
    print(f"Ansatz: RealAmplitudes")
    print(f"Rotations: RY only (real amplitudes)")
    print(f"Parameters: {ansatz.num_parameters}")

    sampler = StatevectorSampler()

    # Use AdaptiveHGLE for auto-configuration
    adaptive = AdaptiveHGLE(sampler, ansatz, cost_op)

    np.random.seed(42)
    x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

    print(f"\nOptimizing with AdaptiveHGLE...")
    result = minimize(adaptive, x0, method="COBYLA", options={"maxiter": 100})

    print(f"\nResults:")
    print(f"  Selected regime: {adaptive.selected_regime}")
    if adaptive.pilot_diagnostics:
        print(f"  Pilot HES: {adaptive.pilot_diagnostics.hes:.3f}")
        print(f"  Bottleneck: {adaptive.pilot_diagnostics.bottleneck}")
    print(f"  Final energy: {result.fun:.4f}")
    print(f"  Evaluations: {adaptive.eval_count}")

    return result.fun


def example_custom_ansatz():
    """Example: HGLE with a custom user-defined ansatz.

    You can use any parameterized QuantumCircuit with HGLE.
    This example shows a simple custom ansatz.
    """
    print("\n" + "=" * 60)
    print("Example: Custom Ansatz")
    print("=" * 60)

    n_qubits = 4
    cost_op = create_ising_hamiltonian(n_qubits)

    # Build custom ansatz
    ansatz = QuantumCircuit(n_qubits)

    # Create parameters
    n_params = 3 * n_qubits
    params = [Parameter(f"θ_{i}") for i in range(n_params)]

    # Layer 1: Hadamard + RZ
    ansatz.h(range(n_qubits))
    for i in range(n_qubits):
        ansatz.rz(params[i], i)

    # Entanglement: All-to-all CZ
    for i in range(n_qubits):
        for j in range(i + 1, n_qubits):
            ansatz.cz(i, j)

    # Layer 2: RY
    for i in range(n_qubits):
        ansatz.ry(params[n_qubits + i], i)

    # Layer 3: RZ
    for i in range(n_qubits):
        ansatz.rz(params[2 * n_qubits + i], i)

    print(f"Ansatz: Custom (H-RZ-CZ-RY-RZ)")
    print(f"Parameters: {len(params)}")
    print(f"Depth: {ansatz.decompose().depth()}")

    sampler = StatevectorSampler()
    hgle = HGLESampler(
        sampler,
        ansatz,
        cost_op,
        config=HGLEConfig(n_samples=1024, rank=6),
    )

    np.random.seed(42)
    x0 = np.random.uniform(0, np.pi, len(params))

    print(f"\nOptimizing with COBYLA...")
    result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 100})

    print(f"\nResults:")
    print(f"  Final energy: {result.fun:.4f}")
    print(f"  Evaluations: {hgle.eval_count}")

    return result.fun


def example_hgle_class():
    """Example: Using the high-level HGLE class with different ansatzes.

    The HGLE class provides a MinimumEigensolver-like interface
    that works with any ansatz type.
    """
    print("\n" + "=" * 60)
    print("Example: HGLE Class with Different Ansatzes")
    print("=" * 60)

    n_qubits = 4
    cost_op = create_ising_hamiltonian(n_qubits)
    sampler = StatevectorSampler()

    ansatzes = {
        "EfficientSU2": create_efficient_su2(n_qubits, reps=1),
        "RealAmplitudes": create_real_amplitudes(n_qubits, reps=1),
        "TwoLocal": create_two_local(n_qubits, ["ry"], "cx", "linear", reps=1),
    }

    print(f"\n{'Ansatz':<18} {'Params':<8} {'Energy':<12} {'Evals':<8} {'Time (s)':<10}")
    print("-" * 60)

    results = {}
    for name, ansatz in ansatzes.items():
        hgle = HGLE(sampler, ansatz, optimizer="adaptive")
        result = hgle.compute_minimum_eigenvalue(cost_op)

        results[name] = result
        print(
            f"{name:<18} {ansatz.num_parameters:<8} {result.eigenvalue:<12.4f} "
            f"{result.optimizer_evals:<8} {result.optimizer_time:<10.2f}"
        )

    return results


def example_maxcut_with_efficientsu2():
    """Example: Solving MaxCut using EfficientSU2 instead of QAOAAnsatz.

    This demonstrates that HGLE is not tied to QAOA — any hardware-efficient
    ansatz can be used for combinatorial optimization problems like MaxCut.
    """
    print("\n" + "=" * 60)
    print("Example: MaxCut with EfficientSU2 (VQE-style)")
    print("=" * 60)

    from vqa_hgle.utils import maxcut_operator

    # Define a small graph
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]
    n_qubits = 4

    # Create MaxCut Hamiltonian (Ising form)
    cost_op = maxcut_operator(edges, n_qubits=n_qubits)
    print(f"Graph: {n_qubits} nodes, {len(edges)} edges")
    print(f"Edges: {edges}")

    # Use EfficientSU2 instead of QAOAAnsatz
    ansatz = create_efficient_su2(n_qubits, reps=2)
    print(f"\nAnsatz: EfficientSU2 (reps=2)")
    print(f"Parameters: {ansatz.num_parameters}")

    sampler = StatevectorSampler()

    # Use AdaptiveHGLE for auto-configuration
    adaptive = AdaptiveHGLE(sampler, ansatz, cost_op)

    np.random.seed(42)
    x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

    print(f"\nOptimizing with COBYLA...")
    result = minimize(adaptive, x0, method="COBYLA", options={"maxiter": 150})

    # Analyze solution
    from qiskit.quantum_info import Statevector

    opt_circuit = ansatz.assign_parameters(result.x)
    sv = Statevector(opt_circuit)
    probs = sv.probabilities_dict()
    best_bitstring = max(probs, key=probs.get)

    # Compute cut value
    cut_value = sum(
        1 for i, j in edges if best_bitstring[-(i + 1)] != best_bitstring[-(j + 1)]
    )

    # Brute force optimal
    best_cut = 0
    for x in range(2**n_qubits):
        bs = format(x, f"0{n_qubits}b")
        cut = sum(1 for i, j in edges if bs[i] != bs[j])
        best_cut = max(best_cut, cut)

    print(f"\nResults:")
    print(f"  HGLE energy: {result.fun:.4f}")
    print(f"  Selected regime: {adaptive.selected_regime}")
    print(f"  Best bitstring: {best_bitstring}")
    print(f"  Cut value: {cut_value} / {best_cut} (optimal)")
    print(f"  Approximation ratio: {cut_value / best_cut:.3f}")
    print(f"  Evaluations: {adaptive.eval_count}")

    return result.fun


def comparison_with_exact():
    """Compare HGLE results with exact diagonalization."""
    print("\n" + "=" * 60)
    print("Comparison: HGLE vs Exact Diagonalization")
    print("=" * 60)

    n_qubits = 4
    cost_op = create_ising_hamiltonian(n_qubits, J=1.0, h=0.5)

    # Exact ground state energy via diagonalization
    import numpy as np

    H_matrix = cost_op.to_matrix()
    eigenvalues = np.linalg.eigvalsh(H_matrix)
    exact_energy = eigenvalues[0]
    print(f"\nExact ground state energy: {exact_energy:.6f}")

    # HGLE with EfficientSU2
    ansatz = create_efficient_su2(n_qubits, reps=3)  # More layers for better approximation
    sampler = StatevectorSampler()

    hgle = HGLE(sampler, ansatz, optimizer="adaptive")
    result = hgle.compute_minimum_eigenvalue(cost_op)

    print(f"\nHGLE Results (EfficientSU2, reps=3):")
    print(f"  Found energy: {result.eigenvalue:.6f}")
    print(f"  Error: {abs(result.eigenvalue - exact_energy):.6f}")
    print(f"  Relative error: {abs(result.eigenvalue - exact_energy) / abs(exact_energy) * 100:.2f}%")
    print(f"  Evaluations: {result.optimizer_evals}")


def example_energy_convergence():
    """Example: Tracking and visualizing energy convergence with HGLESampler.

    HGLESampler automatically tracks optimization history:
    - energy_history: energy at each evaluation
    - kappa_history: compression ratio κ_r at each evaluation
    - hes_history: HES diagnostic scores (when track_diagnostics=True)

    This example shows how to access and analyze these convergence metrics.
    """
    print("\n" + "=" * 60)
    print("Example: Energy Convergence Tracking")
    print("=" * 60)

    n_qubits = 4
    cost_op = create_ising_hamiltonian(n_qubits, J=1.0, h=0.5)

    # Use EfficientSU2 ansatz
    ansatz = create_efficient_su2(n_qubits, reps=2)
    print(f"Ansatz: EfficientSU2 (reps=2)")
    print(f"Parameters: {ansatz.num_parameters}")

    sampler = StatevectorSampler()

    # Enable diagnostics tracking for full convergence info
    hgle = HGLESampler(
        sampler,
        ansatz,
        cost_op,
        config=HGLEConfig(n_samples=1024, rank=8, track_diagnostics=True),
    )

    np.random.seed(42)
    x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

    print(f"\nOptimizing with COBYLA (tracking convergence)...")
    result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 100})

    # Access convergence history
    print(f"\nConvergence Summary:")
    print(f"  Total evaluations: {hgle.eval_count}")
    print(f"  Energy history length: {len(hgle.energy_history)}")
    print(f"  Kappa history length: {len(hgle.kappa_history)}")
    print(f"  HES history length: {len(hgle.hes_history)}")

    # Energy convergence analysis
    initial_energy = hgle.energy_history[0]
    final_energy = hgle.energy_history[-1]
    best_energy = min(hgle.energy_history)
    print(f"\nEnergy Convergence:")
    print(f"  Initial energy: {initial_energy:.4f}")
    print(f"  Final energy: {final_energy:.4f}")
    print(f"  Best energy: {best_energy:.4f}")
    print(f"  Improvement: {initial_energy - best_energy:.4f}")

    # Compression ratio (κ_r) analysis
    kappa_values = hgle.kappa_history
    print(f"\nCompression Ratio (κ_r):")
    print(f"  Initial κ_r: {kappa_values[0]:.4f}")
    print(f"  Final κ_r: {kappa_values[-1]:.4f}")
    print(f"  Mean κ_r: {np.mean(kappa_values):.4f}")
    print(f"  Min κ_r: {min(kappa_values):.4f}")

    # HES analysis (if diagnostics enabled)
    if hgle.hes_history:
        hes_values = hgle.hes_history
        print(f"\nHES Diagnostic Scores:")
        print(f"  Initial HES: {hes_values[0]:.3f}")
        print(f"  Final HES: {hes_values[-1]:.3f}")
        print(f"  Mean HES: {np.mean(hes_values):.3f}")

    # Print convergence trajectory (first and last 5 iterations)
    print(f"\nConvergence Trajectory:")
    print(f"  {'Iter':<6} {'Energy':<12} {'κ_r':<10} {'HES':<10}")
    print(f"  {'-'*38}")

    n_history = len(hgle.energy_history)
    indices_to_show = list(range(min(5, n_history)))
    if n_history > 10:
        indices_to_show.append("...")
        indices_to_show.extend(range(n_history - 5, n_history))
    elif n_history > 5:
        indices_to_show.extend(range(5, n_history))

    for idx in indices_to_show:
        if idx == "...":
            print(f"  {'...':<6} {'...':<12} {'...':<10} {'...':<10}")
        else:
            hes_val = hgle.hes_history[idx] if hgle.hes_history else float("nan")
            print(
                f"  {idx:<6} {hgle.energy_history[idx]:<12.4f} "
                f"{hgle.kappa_history[idx]:<10.4f} {hes_val:<10.3f}"
            )

    return hgle.energy_history, hgle.kappa_history, hgle.hes_history


def example_convergence_comparison():
    """Example: Compare convergence across different ansatz types.

    This example runs HGLE optimization on the same problem with different
    ansatzes and compares their convergence behavior.
    """
    print("\n" + "=" * 60)
    print("Example: Convergence Comparison Across Ansatzes")
    print("=" * 60)

    n_qubits = 4
    cost_op = create_ising_hamiltonian(n_qubits, J=1.0, h=0.5)
    sampler = StatevectorSampler()

    ansatzes = {
        "EfficientSU2": create_efficient_su2(n_qubits, reps=2),
        "RealAmplitudes": create_real_amplitudes(n_qubits, reps=2),
        "TwoLocal": create_two_local(n_qubits, ["ry"], "cz", "linear", reps=2),
    }

    results = {}
    for name, ansatz in ansatzes.items():
        hgle = HGLESampler(
            sampler,
            ansatz,
            cost_op,
            config=HGLEConfig(n_samples=1024, rank=8),
        )

        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

        minimize(hgle, x0, method="COBYLA", options={"maxiter": 80})

        results[name] = {
            "energy_history": hgle.energy_history.copy(),
            "kappa_history": hgle.kappa_history.copy(),
            "final_energy": hgle.energy_history[-1],
            "best_energy": min(hgle.energy_history),
            "evals": hgle.eval_count,
        }

    # Compare results
    print(f"\n{'Ansatz':<18} {'Params':<8} {'Evals':<8} {'Best E':<12} {'Final E':<12} {'Avg κ_r':<10}")
    print("-" * 70)
    for name, ans in ansatzes.items():
        r = results[name]
        avg_kappa = np.mean(r["kappa_history"])
        print(
            f"{name:<18} {ans.num_parameters:<8} {r['evals']:<8} "
            f"{r['best_energy']:<12.4f} {r['final_energy']:<12.4f} {avg_kappa:<10.4f}"
        )

    return results


def main():
    print("=" * 60)
    print("HGLE with Different VQE Ansatz Types")
    print("=" * 60)
    print("\nHGLE is ansatz-agnostic: it works with any parameterized circuit.")
    print("The only requirement is that the Hamiltonian must be Ising (Z, ZZ terms).")

    # Run examples
    example_efficientsu2()
    example_twolocal()
    example_realamplitudes()
    example_custom_ansatz()
    example_maxcut_with_efficientsu2()
    example_hgle_class()
    comparison_with_exact()
    example_energy_convergence()
    example_convergence_comparison()

    print("\n" + "=" * 60)
    print("All examples completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
