#!/usr/bin/env python3
"""
Example: Solving Market Split (Number Partitioning) with HGLE-optimized QAOA

The Market Split problem seeks to divide items with values into two subsets
such that the difference in total values is minimized:

    minimize |Σ_{i∈S} v_i - Σ_{i∈S̄} v_i|

This is equivalent to minimizing (Σ v_i z_i)² where z_i ∈ {-1, +1}.

Applications:
- Fair division of resources between teams
- Load balancing between servers
- Portfolio balancing
- Task scheduling between workers

The problem maps to a 2-local Ising Hamiltonian, making it ideal for HGLE.

Usage:
    python examples/market_split_example.py
"""

import numpy as np
from scipy.optimize import minimize

from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import Statevector

from _utils import create_qaoa_ansatz, create_efficient_su2

from qiskit_addon_hgle import (
    HGLE,
    AdaptiveHGLE,
    HGLEConfig,
    HGLESampler,
    MarketSplitSystem,
)
from qiskit_addon_hgle.utils import (
    market_split_hamiltonian,
    market_split_imbalance,
    market_split_subset_sums,
    brute_force_market_split,
    generate_random_values,
)


def get_best_bitstring(ansatz, params):
    """Get the most probable bitstring from an optimized circuit."""
    bound_circuit = ansatz.assign_parameters(params)
    sv = Statevector(bound_circuit)
    probs = sv.probabilities_dict()
    best_bitstring = max(probs, key=probs.get)
    return best_bitstring, probs[best_bitstring]


def evaluate_solution(bitstring, values):
    """Evaluate a bitstring as a Market Split solution."""
    n = len(values)
    # Convert Qiskit bitstring to assignment
    assignment = [int(bitstring[n - 1 - i]) for i in range(n)]
    sum_s, sum_s_bar = market_split_subset_sums(assignment, values)
    imbalance = abs(sum_s - sum_s_bar)
    return imbalance, sum_s, sum_s_bar, assignment


def example_basic_market_split():
    """Basic Market Split optimization with HGLE."""
    print("\n" + "=" * 60)
    print("Example: Basic Market Split (n=6)")
    print("=" * 60)

    values = [3, 1, 1, 2, 2, 1]  # Total = 10
    n = len(values)

    print(f"Item values: {values}")
    print(f"Total value: {sum(values)}")
    print(f"Target per subset: {sum(values) / 2}")

    # Get optimal solution
    opt_imbalance, opt_bs, opt_s, opt_s_bar = brute_force_market_split(values)
    print(f"\nOptimal solution:")
    print(f"  Imbalance: {opt_imbalance}")
    print(f"  Subset sums: {opt_s}, {opt_s_bar}")

    # Create Hamiltonian and ansatz
    H = market_split_hamiltonian(values)
    ansatz = create_qaoa_ansatz(H, reps=2)
    sampler = StatevectorSampler()

    hgle = HGLESampler(
        sampler,
        ansatz,
        H,
        config=HGLEConfig(n_samples=512, rank=6, track_diagnostics=True),
    )

    np.random.seed(42)
    x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

    print(f"\nOptimizing with COBYLA...")
    result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 100})

    # Analyze solution
    best_bs, prob = get_best_bitstring(ansatz, result.x)
    imbalance, sum_s, sum_s_bar, assignment = evaluate_solution(best_bs, values)

    print(f"\nResults:")
    print(f"  HGLE energy: {result.fun:.4f}")
    print(f"  Best bitstring: {best_bs} (prob={prob:.3f})")
    print(f"  Imbalance: {imbalance} (optimal: {opt_imbalance})")
    print(f"  Subset S sum: {sum_s}")
    print(f"  Subset S̄ sum: {sum_s_bar}")
    print(f"  Evaluations: {hgle.eval_count}")
    print(f"  Mean κ_r: {np.mean(hgle.kappa_history):.4f}")

    # Show partition
    subset_s = [values[i] for i, a in enumerate(assignment) if a == 0]
    subset_s_bar = [values[i] for i, a in enumerate(assignment) if a == 1]
    print(f"\n  Partition: S={subset_s}, S̄={subset_s_bar}")

    return result.fun


def example_adaptive_market_split():
    """Market Split with adaptive regime selection."""
    print("\n" + "=" * 60)
    print("Example: Adaptive HGLE for Market Split (n=8)")
    print("=" * 60)

    values = generate_random_values(8, low=1, high=20, seed=42)
    n = len(values)

    print(f"Item values: {values.tolist()}")
    print(f"Total value: {sum(values)}")

    opt_imbalance, opt_bs, opt_s, opt_s_bar = brute_force_market_split(values)
    print(f"Optimal imbalance: {opt_imbalance}")

    H = market_split_hamiltonian(values)
    ansatz = create_qaoa_ansatz(H, reps=2)
    sampler = StatevectorSampler()

    adaptive = AdaptiveHGLE(sampler, ansatz, H)

    np.random.seed(42)
    x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

    print(f"\nOptimizing with AdaptiveHGLE...")
    result = minimize(adaptive, x0, method="COBYLA", options={"maxiter": 120})

    best_bs, prob = get_best_bitstring(ansatz, result.x)
    imbalance, sum_s, sum_s_bar, _ = evaluate_solution(best_bs, values)

    print(f"\nResults:")
    print(f"  Selected regime: {adaptive.selected_regime}")
    if adaptive.pilot_diagnostics:
        print(f"  Pilot HES: {adaptive.pilot_diagnostics.hes:.3f}")
    print(f"  HGLE energy: {result.fun:.4f}")
    print(f"  Imbalance: {imbalance} (optimal: {opt_imbalance})")
    print(f"  Subset sums: {sum_s}, {sum_s_bar}")
    print(f"  Evaluations: {adaptive.eval_count}")

    return result.fun


def example_market_split_system():
    """Using MarketSplitSystem class for structured access."""
    print("\n" + "=" * 60)
    print("Example: MarketSplitSystem Class (n=10)")
    print("=" * 60)

    values = generate_random_values(10, low=5, high=50, seed=123)
    system = MarketSplitSystem(values)

    print(f"MarketSplitSystem properties:")
    print(f"  n_qubits: {system.n_qubits}")
    print(f"  total_value: {system.total_value}")
    print(f"  target_sum: {system.target_sum}")
    print(f"  effective_size: {system.effective_size()}")
    print(f"  Interaction counts: {system.get_interaction_counts()}")

    opt_imbalance, _, _, _ = brute_force_market_split(values)
    print(f"\nOptimal imbalance: {opt_imbalance}")

    H = system.get_hamiltonian()
    ansatz = create_efficient_su2(system.n_qubits, reps=2)
    sampler = StatevectorSampler()

    hgle = HGLESampler(
        sampler,
        ansatz,
        H,
        config=HGLEConfig(n_samples=1024, rank=12, track_diagnostics=True),
    )

    np.random.seed(42)
    x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

    print(f"\nOptimizing...")
    result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 150})

    best_bs, prob = get_best_bitstring(ansatz, result.x)

    # Use system to evaluate
    evaluation = system.evaluate_bitstring(best_bs)

    print(f"\nResults:")
    print(f"  HGLE energy: {result.fun:.4f}")
    print(f"  Best bitstring: {best_bs}")
    print(f"  Imbalance: {evaluation['imbalance']} (optimal: {opt_imbalance})")
    print(f"  Sum S: {evaluation['sum_s']}, Sum S̄: {evaluation['sum_s_bar']}")
    print(f"  Subset S items: {evaluation['subset_s']}")
    print(f"  Subset S̄ items: {evaluation['subset_s_bar']}")
    print(f"  Evaluations: {hgle.eval_count}")

    return result.fun


def example_multi_start_optimization():
    """Multi-start optimization for better solutions."""
    print("\n" + "=" * 60)
    print("Example: Multi-Start Market Split (n=8)")
    print("=" * 60)

    values = [7, 13, 5, 11, 3, 17, 2, 8]  # Total = 66
    n = len(values)

    print(f"Item values: {values}")
    print(f"Total value: {sum(values)}")

    opt_imbalance, opt_bs, _, _ = brute_force_market_split(values)
    print(f"Optimal imbalance: {opt_imbalance}")

    H = market_split_hamiltonian(values)
    ansatz = create_qaoa_ansatz(H, reps=3)
    sampler = StatevectorSampler()

    best_imbalance = float("inf")
    best_result = None
    best_partition = None

    num_starts = 5
    print(f"\nRunning {num_starts} optimization starts...")

    for i, seed in enumerate([42, 123, 456, 789, 999]):
        hgle = HGLESampler(
            sampler,
            ansatz,
            H,
            config=HGLEConfig(n_samples=512, rank=8),
        )

        np.random.seed(seed)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

        result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 100})

        bs, _ = get_best_bitstring(ansatz, result.x)
        imbalance, sum_s, sum_s_bar, assignment = evaluate_solution(bs, values)

        print(f"  Start {i + 1}: imbalance={imbalance}, sums=({sum_s}, {sum_s_bar})")

        if imbalance < best_imbalance:
            best_imbalance = imbalance
            best_result = result
            best_partition = assignment

    print(f"\nBest Solution Found:")
    subset_s = [values[i] for i, a in enumerate(best_partition) if a == 0]
    subset_s_bar = [values[i] for i, a in enumerate(best_partition) if a == 1]
    print(f"  Subset S: {subset_s} = {sum(subset_s)}")
    print(f"  Subset S̄: {subset_s_bar} = {sum(subset_s_bar)}")
    print(f"  Imbalance: {best_imbalance} (optimal: {opt_imbalance})")
    print(f"  Quality: {'Optimal!' if best_imbalance == opt_imbalance else 'Near-optimal'}")

    return best_result.fun


def example_hgle_class():
    """Using the high-level HGLE class for Market Split."""
    print("\n" + "=" * 60)
    print("Example: HGLE Class for Market Split (n=6)")
    print("=" * 60)

    values = [2, 3, 5, 7, 11, 13]  # Primes, total = 41
    n = len(values)

    print(f"Item values: {values}")
    print(f"Total value: {sum(values)}")

    opt_imbalance, _, _, _ = brute_force_market_split(values)
    print(f"Optimal imbalance: {opt_imbalance}")

    H = market_split_hamiltonian(values)
    ansatz = create_qaoa_ansatz(H, reps=2)
    sampler = StatevectorSampler()

    hgle = HGLE(sampler, ansatz, optimizer="adaptive")

    print(f"\nOptimizing with HGLE class...")
    hgle_result = hgle.compute_minimum_eigenvalue(H)

    # Analyze solution
    opt_circuit = hgle_result.optimal_circuit
    sv = Statevector(opt_circuit)
    probs = sv.probabilities_dict()
    best_bs = max(probs, key=probs.get)
    imbalance, sum_s, sum_s_bar, _ = evaluate_solution(best_bs, values)

    print(f"\nResults:")
    print(f"  Eigenvalue: {hgle_result.eigenvalue:.4f}")
    print(f"  Selected regime: {hgle_result.selected_regime}")
    print(f"  Imbalance: {imbalance} (optimal: {opt_imbalance})")
    print(f"  Subset sums: {sum_s}, {sum_s_bar}")
    print(f"  Evaluations: {hgle_result.optimizer_evals}")
    print(f"  Time: {hgle_result.optimizer_time:.2f}s")

    return hgle_result.eigenvalue


def example_convergence_tracking():
    """Analyzing HGLE convergence for Market Split."""
    print("\n" + "=" * 60)
    print("Example: Market Split Convergence Analysis (n=6)")
    print("=" * 60)

    values = [4, 7, 2, 9, 3, 5]  # Total = 30
    n = len(values)

    print(f"Item values: {values}")
    opt_imbalance, _, _, _ = brute_force_market_split(values)
    print(f"Optimal imbalance: {opt_imbalance}")

    H = market_split_hamiltonian(values)
    ansatz = create_qaoa_ansatz(H, reps=3)
    sampler = StatevectorSampler()

    hgle = HGLESampler(
        sampler,
        ansatz,
        H,
        config=HGLEConfig(n_samples=512, rank=8, track_diagnostics=True),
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

    if hgle.hes_history:
        print(f"\nHES Diagnostics:")
        print(f"  Initial: {hgle.hes_history[0]:.3f}")
        print(f"  Final: {hgle.hes_history[-1]:.3f}")
        print(f"  Mean: {np.mean(hgle.hes_history):.3f}")

    return result.fun


def example_real_world_scenario():
    """Real-world scenario: dividing tasks between two teams."""
    print("\n" + "=" * 60)
    print("Example: Task Distribution Between Teams")
    print("=" * 60)

    # Task effort estimates (in hours)
    tasks = {
        "API Development": 40,
        "Frontend Design": 25,
        "Database Migration": 35,
        "Testing": 20,
        "Documentation": 15,
        "Code Review": 10,
        "Deployment": 12,
        "Monitoring Setup": 8,
    }

    task_names = list(tasks.keys())
    values = list(tasks.values())
    n = len(values)

    print("Tasks and effort estimates:")
    for name, hours in tasks.items():
        print(f"  {name}: {hours}h")
    print(f"\nTotal effort: {sum(values)} hours")
    print(f"Target per team: {sum(values) / 2} hours")

    opt_imbalance, _, opt_s, opt_s_bar = brute_force_market_split(values)
    print(f"Optimal imbalance: {opt_imbalance} hours")

    # Solve with HGLE
    H = market_split_hamiltonian(values)
    ansatz = create_qaoa_ansatz(H, reps=3)
    sampler = StatevectorSampler()

    # Multiple starts for best result
    best_assignment = None
    best_imbalance = float("inf")

    for seed in [42, 123, 456]:
        hgle = HGLESampler(
            sampler, ansatz, H,
            config=HGLEConfig(n_samples=512, rank=8),
        )

        np.random.seed(seed)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

        result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 100})

        bs, _ = get_best_bitstring(ansatz, result.x)
        imbalance, _, _, assignment = evaluate_solution(bs, values)

        if imbalance < best_imbalance:
            best_imbalance = imbalance
            best_assignment = assignment

    # Display result
    team_a = [(task_names[i], values[i]) for i, a in enumerate(best_assignment) if a == 0]
    team_b = [(task_names[i], values[i]) for i, a in enumerate(best_assignment) if a == 1]

    sum_a = sum(h for _, h in team_a)
    sum_b = sum(h for _, h in team_b)

    print(f"\n--- Recommended Task Distribution ---")
    print(f"\nTeam A ({sum_a} hours):")
    for task, hours in team_a:
        print(f"  - {task}: {hours}h")

    print(f"\nTeam B ({sum_b} hours):")
    for task, hours in team_b:
        print(f"  - {task}: {hours}h")

    print(f"\nImbalance: {best_imbalance} hours")
    print(f"Quality: {'Optimal!' if best_imbalance == opt_imbalance else 'Near-optimal'}")


def main():
    print("=" * 60)
    print("HGLE-QAOA Market Split (Number Partitioning) Examples")
    print("=" * 60)
    print("\nMarket Split divides items into two subsets to minimize")
    print("the difference in total values. It maps to a 2-local Ising")
    print("Hamiltonian: H = (Σ v_i Z_i)²")

    example_basic_market_split()
    example_adaptive_market_split()
    example_market_split_system()
    example_multi_start_optimization()
    example_hgle_class()
    example_convergence_tracking()
    example_real_world_scenario()

    print("\n" + "=" * 60)
    print("All Market Split examples completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
