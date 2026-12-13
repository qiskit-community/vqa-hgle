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
Example: Solving LABS (Low Autocorrelation Binary Sequences) with HGLE-optimized VQE

The LABS problem seeks binary sequences with minimal autocorrelation:
    E(s) = Σ_{k=1}^{n-1} C_k²
    where C_k = Σ_i s_i · s_{i+k}

The merit factor F = n² / (2E) measures sequence quality.
Best known merit factors grow slowly with n (asymptotically ~12.32 conjectured).

LABS requires 4-body ZZZZ interactions in the quantum Hamiltonian, extending
beyond standard 2-local Ising models. HGLE auto-detects this and uses
higher-order feature extraction.

Usage:
    python examples/labs_example.py
"""

import numpy as np
from scipy.optimize import minimize

from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import Statevector

from _utils import create_efficient_su2, create_real_amplitudes

from vqa_hgle import (
    HGLE,
    AdaptiveHGLE,
    HGLEConfig,
    HGLESampler,
    LABSSystem,
    TrustRegionConfig,
)
from vqa_hgle.utils import (
    labs_hamiltonian,
    labs_energy,
    labs_merit_factor,
    bitstring_to_sequence,
    brute_force_labs,
)


def get_best_bitstring(ansatz, params):
    """Get the most probable bitstring from an optimized circuit."""
    bound_circuit = ansatz.assign_parameters(params)
    sv = Statevector(bound_circuit)
    probs = sv.probabilities_dict()
    best_bitstring = max(probs, key=probs.get)
    return best_bitstring, probs[best_bitstring]


def evaluate_solution(bitstring, n):
    """Evaluate a bitstring as a LABS solution."""
    seq = [1 - 2 * int(bitstring[n - 1 - i]) for i in range(n)]
    energy = labs_energy(seq)
    merit = labs_merit_factor(seq)
    return energy, merit, seq


def example_basic_labs():
    """Basic LABS optimization with HGLE."""
    print("\n" + "=" * 60)
    print("Example: Basic LABS Optimization (n=5)")
    print("=" * 60)

    n = 5
    H = labs_hamiltonian(n)

    # Get optimal for comparison
    opt_energy, opt_bitstring, opt_merit = brute_force_labs(n)
    print(f"Sequence length: n={n}")
    print(f"Optimal energy: {opt_energy}")
    print(f"Optimal merit factor: {opt_merit:.2f}")
    print(f"Optimal sequence: {bitstring_to_sequence(opt_bitstring).tolist()}")

    # Create ansatz and HGLE sampler
    ansatz = create_efficient_su2(n, reps=2)
    sampler = StatevectorSampler()

    hgle = HGLESampler(
        sampler,
        ansatz,
        H,
        config=HGLEConfig(n_samples=512, rank=8, track_diagnostics=True),
    )

    # Verify higher-order detection
    print(f"\nHGLE auto-detection:")
    print(f"  Hamiltonian locality: {hgle.locality}")
    print(f"  Is higher-order: {hgle.is_higher_order}")
    print(f"  Number of interactions: {len(hgle.interactions)}")

    np.random.seed(42)
    x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

    print(f"\nOptimizing with COBYLA...")
    result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 100})

    # Analyze solution
    best_bs, prob = get_best_bitstring(ansatz, result.x)
    found_energy, found_merit, found_seq = evaluate_solution(best_bs, n)

    print(f"\nResults:")
    print(f"  HGLE energy: {result.fun:.4f}")
    print(f"  Best bitstring: {best_bs} (prob={prob:.3f})")
    print(f"  LABS energy: {found_energy} (optimal: {opt_energy})")
    print(f"  Merit factor: {found_merit:.2f} (optimal: {opt_merit:.2f})")
    print(f"  Sequence: {found_seq}")
    print(f"  Evaluations: {hgle.eval_count}")
    print(f"  Mean κ_r: {np.mean(hgle.kappa_history):.4f}")

    return result.fun


def example_adaptive_labs():
    """LABS optimization with adaptive regime selection."""
    print("\n" + "=" * 60)
    print("Example: Adaptive HGLE for LABS (n=6)")
    print("=" * 60)

    n = 6
    H = labs_hamiltonian(n)

    opt_energy, opt_bitstring, opt_merit = brute_force_labs(n)
    print(f"Sequence length: n={n}")
    print(f"Optimal: energy={opt_energy}, merit={opt_merit:.2f}")

    ansatz = create_efficient_su2(n, reps=2)
    sampler = StatevectorSampler()

    adaptive = AdaptiveHGLE(sampler, ansatz, H)

    np.random.seed(42)
    x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

    print(f"\nOptimizing with AdaptiveHGLE...")
    result = minimize(adaptive, x0, method="COBYLA", options={"maxiter": 120})

    best_bs, prob = get_best_bitstring(ansatz, result.x)
    found_energy, found_merit, _ = evaluate_solution(best_bs, n)

    print(f"\nResults:")
    print(f"  Selected regime: {adaptive.selected_regime}")
    if adaptive.pilot_diagnostics:
        print(f"  Pilot HES: {adaptive.pilot_diagnostics.hes:.3f}")
    print(f"  HGLE energy: {result.fun:.4f}")
    print(f"  LABS energy: {found_energy}")
    print(f"  Merit factor: {found_merit:.2f}")
    print(f"  Evaluations: {adaptive.eval_count}")

    return result.fun


def example_labs_system():
    """Using LABSSystem class for structured access."""
    print("\n" + "=" * 60)
    print("Example: LABSSystem Class (n=7)")
    print("=" * 60)

    n = 7
    system = LABSSystem(n=n)

    print(f"LABSSystem properties:")
    print(f"  n_qubits: {system.n_qubits}")
    print(f"  n_features: {system.n_features}")
    print(f"  effective_size: {system.effective_size()}")
    print(f"  Interaction counts: {system.get_interaction_counts()}")

    opt_energy, opt_bitstring, opt_merit = brute_force_labs(n)
    print(f"\nOptimal: energy={opt_energy}, merit={opt_merit:.2f}")

    # Get Hamiltonian from system
    H = system.get_hamiltonian()
    ansatz = create_real_amplitudes(n, reps=2)
    sampler = StatevectorSampler()

    hgle = HGLESampler(
        sampler,
        ansatz,
        H,
        config=HGLEConfig(n_samples=1024, rank=12, track_diagnostics=True),
    )

    np.random.seed(123)
    x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

    print(f"\nOptimizing with RealAmplitudes ansatz...")
    result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 150})

    best_bs, prob = get_best_bitstring(ansatz, result.x)

    # Use system to evaluate
    evaluation = system.evaluate_bitstring(best_bs)

    print(f"\nResults:")
    print(f"  HGLE energy: {result.fun:.4f}")
    print(f"  Best bitstring: {best_bs}")
    print(f"  LABS energy: {evaluation['energy']}")
    print(f"  Merit factor: {evaluation['merit_factor']:.2f}")
    print(f"  Sequence: {evaluation['sequence']}")
    print(f"  Evaluations: {hgle.eval_count}")

    return result.fun


def example_convergence_analysis():
    """Analyzing HGLE convergence for LABS."""
    print("\n" + "=" * 60)
    print("Example: LABS Convergence Analysis (n=5)")
    print("=" * 60)

    n = 5
    H = labs_hamiltonian(n)

    opt_energy, _, opt_merit = brute_force_labs(n)
    print(f"Optimal: energy={opt_energy}, merit={opt_merit:.2f}")

    ansatz = create_efficient_su2(n, reps=3)
    sampler = StatevectorSampler()

    hgle = HGLESampler(
        sampler,
        ansatz,
        H,
        config=HGLEConfig(n_samples=512, rank=10, track_diagnostics=True),
    )

    np.random.seed(42)
    x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

    print(f"\nOptimizing...")
    result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 100})

    # Convergence summary
    print(f"\nConvergence Summary:")
    print(f"  Evaluations: {hgle.eval_count}")
    print(f"  Initial energy: {hgle.energy_history[0]:.4f}")
    print(f"  Final energy: {hgle.energy_history[-1]:.4f}")
    print(f"  Best energy: {min(hgle.energy_history):.4f}")
    print(f"  Improvement: {hgle.energy_history[0] - min(hgle.energy_history):.4f}")

    print(f"\nCompression Quality (κ_r):")
    print(f"  Initial: {hgle.kappa_history[0]:.4f}")
    print(f"  Final: {hgle.kappa_history[-1]:.4f}")
    print(f"  Mean: {np.mean(hgle.kappa_history):.4f}")
    print(f"  Min: {min(hgle.kappa_history):.4f}")
    print(f"  Max: {max(hgle.kappa_history):.4f}")

    if hgle.hes_history:
        print(f"\nHES Diagnostics:")
        print(f"  Initial: {hgle.hes_history[0]:.3f}")
        print(f"  Final: {hgle.hes_history[-1]:.3f}")
        print(f"  Mean: {np.mean(hgle.hes_history):.3f}")

    return result.fun


def example_multi_start_optimization():
    """Multi-start optimization for better LABS solutions."""
    print("\n" + "=" * 60)
    print("Example: Multi-Start LABS Optimization (n=6)")
    print("=" * 60)

    n = 6
    H = labs_hamiltonian(n)

    opt_energy, opt_bitstring, opt_merit = brute_force_labs(n)
    print(f"Optimal: energy={opt_energy}, merit={opt_merit:.2f}")
    print(f"Optimal sequence: {bitstring_to_sequence(opt_bitstring).tolist()}")

    ansatz = create_efficient_su2(n, reps=3)
    sampler = StatevectorSampler()

    best_result = None
    best_labs_energy = float("inf")
    best_bitstring = None

    num_starts = 5
    print(f"\nRunning {num_starts} optimization starts...")

    for i, seed in enumerate([42, 123, 456, 789, 999]):
        hgle = HGLESampler(
            sampler,
            ansatz,
            H,
            config=HGLEConfig(n_samples=512, rank=10),
        )

        np.random.seed(seed)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

        result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 100})

        bs, prob = get_best_bitstring(ansatz, result.x)
        found_energy, found_merit, _ = evaluate_solution(bs, n)

        print(f"  Start {i + 1}: LABS_energy={found_energy}, merit={found_merit:.2f}")

        if found_energy < best_labs_energy:
            best_labs_energy = found_energy
            best_result = result
            best_bitstring = bs

    found_energy, found_merit, found_seq = evaluate_solution(best_bitstring, n)

    print(f"\nBest Solution Found:")
    print(f"  Bitstring: {best_bitstring}")
    print(f"  Sequence: {found_seq}")
    print(f"  LABS energy: {found_energy} (optimal: {opt_energy})")
    print(f"  Merit factor: {found_merit:.2f} (optimal: {opt_merit:.2f})")
    print(f"  Approximation ratio: {opt_energy / found_energy if found_energy > 0 else 0:.3f}")

    return best_result.fun


def example_hgle_class():
    """Using the high-level HGLE class for LABS."""
    print("\n" + "=" * 60)
    print("Example: HGLE Class for LABS (n=5)")
    print("=" * 60)

    n = 5
    H = labs_hamiltonian(n)

    opt_energy, _, opt_merit = brute_force_labs(n)
    print(f"Optimal: energy={opt_energy}, merit={opt_merit:.2f}")

    ansatz = create_efficient_su2(n, reps=2)
    sampler = StatevectorSampler()

    # Use high-level HGLE class
    hgle = HGLE(
        sampler,
        ansatz,
        optimizer="adaptive",
        trust_region_config=TrustRegionConfig(max_iterations=100),
    )

    print(f"\nOptimizing with HGLE class (adaptive mode)...")
    result = hgle.compute_minimum_eigenvalue(H)

    # Analyze solution
    opt_circuit = result.optimal_circuit
    sv = Statevector(opt_circuit)
    probs = sv.probabilities_dict()
    best_bs = max(probs, key=probs.get)
    found_energy, found_merit, _ = evaluate_solution(best_bs, n)

    print(f"\nResults:")
    print(f"  Eigenvalue: {result.eigenvalue:.4f}")
    print(f"  Selected regime: {result.selected_regime}")
    print(f"  LABS energy: {found_energy}")
    print(f"  Merit factor: {found_merit:.2f}")
    print(f"  Evaluations: {result.optimizer_evals}")
    print(f"  Time: {result.optimizer_time:.2f}s")

    return result.eigenvalue


def example_scaling():
    """Demonstrate LABS scaling with problem size."""
    print("\n" + "=" * 60)
    print("Example: LABS Scaling Analysis")
    print("=" * 60)

    print(f"\n{'n':>3} | {'Optimal E':>10} | {'Optimal F':>10} | {'#Terms':>8}")
    print("-" * 45)

    for n in [5, 6, 7, 8]:
        opt_energy, _, opt_merit = brute_force_labs(n)
        system = LABSSystem(n=n)

        print(f"{n:>3} | {opt_energy:>10} | {opt_merit:>10.2f} | {system.n_features:>8}")

    print("\nNote: Feature count grows rapidly due to 4-body interactions.")
    print("HGLE compression helps manage this complexity.")


def main():
    print("=" * 60)
    print("HGLE-VQE Low Autocorrelation Binary Sequences (LABS) Examples")
    print("=" * 60)
    print("\nLABS is a challenging optimization problem requiring 4-body")
    print("interactions. HGLE auto-detects this and uses higher-order")
    print("feature extraction for effective compression.")

    example_basic_labs()
    example_adaptive_labs()
    example_labs_system()
    example_convergence_analysis()
    example_multi_start_optimization()
    example_hgle_class()
    example_scaling()

    print("\n" + "=" * 60)
    print("All LABS examples completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
