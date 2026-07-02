"""Comprehensive benchmark comparing HGLE, AdaptiveHGLE, and Multi-Fidelity HGLE.

This experiment establishes the benefits of each HGLE variant using the correct
Approximation Ratio calculation for MaxCut:

    AR = cut_value / optimal_cut * 100

where cut_value = (total_weight - ⟨H⟩) / 2

The ZZ Hamiltonian H = Σ w_ij Z_i Z_j gives:
- ⟨H⟩ = +w if edge (i,j) is NOT cut (same partition)
- ⟨H⟩ = -w if edge (i,j) IS cut (different partition)

So: ⟨H⟩ = (uncut_weight) - (cut_weight) = total_weight - 2*cut_value

Run:
    python experiments/benchmark_hgle_variants.py [--seeds 5] [--output results.json]
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from qiskit.circuit.library import QAOAAnsatz
from qiskit.primitives import BackendSamplerV2
from qiskit.quantum_info import SparsePauliOp
from scipy.optimize import minimize

try:
    from qiskit_aer import AerSimulator
    from qiskit_aer.primitives import EstimatorV2 as AerEstimator
    HAS_AER = True
except ImportError:
    HAS_AER = False

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

from qiskit_addon_hgle import (
    AdaptiveConfig,
    AdaptiveHGLE,
    AdaptiveMultiFidelityCompression,
    DirectCompression,
    HGLEConfig,
    HGLESampler,
    LeverageCompression,
    ParityBasisCompression,
)


# =============================================================================
# Hamiltonian and Graph Utilities
# =============================================================================

def create_zz_hamiltonian(n_qubits: int, edges: list[tuple[int, int, float]]) -> SparsePauliOp:
    """Create ZZ Hamiltonian: H = Σ w_ij Z_i Z_j"""
    pauli_list = []
    for i, j, w in edges:
        z_str = ['I'] * n_qubits
        z_str[i] = 'Z'
        z_str[j] = 'Z'
        pauli_list.append((''.join(z_str), w))
    return SparsePauliOp.from_list(pauli_list).simplify()


def compute_optimal_cut(n: int, edges: list[tuple[int, int, float]]) -> float:
    """Compute optimal MaxCut value via brute force."""
    if n > 20:
        raise ValueError(f"Brute force too slow for n={n}")

    best_cut = 0
    for bits in range(2**n):
        cut = sum(w for i, j, w in edges if ((bits >> i) & 1) != ((bits >> j) & 1))
        best_cut = max(best_cut, cut)
    return best_cut


def load_benchmark_instance(path: Path) -> tuple[int, list[tuple[int, int, float]]]:
    """Load instance from QAOA-Parameter-Setting benchmark format."""
    with open(path) as f:
        data = json.load(f)

    edges_raw = data.get('edge list', [])
    edges = []
    max_node = 0
    for e in edges_raw:
        if isinstance(e, dict):
            i, j = e['nodes']
            w = e.get('weight', 1)
        else:
            i, j = e[0], e[1]
            w = e[2] if len(e) > 2 else 1
        edges.append((i, j, float(w)))
        max_node = max(max_node, i, j)

    return max_node + 1, edges


def generate_regular_graph(n: int, degree: int, seed: int = 42) -> list[tuple[int, int, float]]:
    """Generate a random regular graph."""
    rng = np.random.default_rng(seed)

    if n * degree % 2 != 0:
        raise ValueError(f"n={n} * degree={degree} must be even")

    max_attempts = 100
    for _ in range(max_attempts):
        stubs = []
        for v in range(n):
            stubs.extend([v] * degree)
        rng.shuffle(stubs)
        edges = set()
        valid = True
        for i in range(0, len(stubs), 2):
            u, v = stubs[i], stubs[i + 1]
            if u == v or (min(u, v), max(u, v)) in edges:
                valid = False
                break
            edges.add((min(u, v), max(u, v)))
        if valid:
            return [(i, j, 1.0) for i, j in edges]

    # Fallback: ring
    edges = set()
    for i in range(n):
        edges.add((i, (i + 1) % n))
    return [(i, j, 1.0) for i, j in edges]


# =============================================================================
# Result Data Class
# =============================================================================

@dataclass
class MethodResult:
    """Result from running a method."""
    method: str
    graph_type: str
    n_qubits: int
    n_edges: int
    seed: int
    max_iter: int
    final_energy: float
    cut_value: float
    optimal_cut: float
    approximation_ratio: float
    n_fevals: int
    wall_time: float


# =============================================================================
# Experiment Runner
# =============================================================================

def get_true_energy(params, ansatz, H, estimator):
    """Get actual expectation value via Estimator."""
    bound_circuit = ansatz.assign_parameters(params)
    pub = (bound_circuit, [H])
    job = estimator.run([pub])
    result = job.result()[0]
    return float(result.data.evs[0])


def run_method(
    method_name: str,
    ansatz: QAOAAnsatz,
    H: SparsePauliOp,
    sampler,
    estimator,
    total_weight: float,
    optimal_cut: float,
    max_iter: int,
    seed: int,
) -> tuple[float, float, float, int, float]:
    """Run optimization and return (energy, cut_value, ar, n_fevals, wall_time)."""
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(-np.pi, np.pi, ansatz.num_parameters)

    n_fevals = 0

    def tracked_objective(obj_fn):
        def wrapper(x):
            nonlocal n_fevals
            n_fevals += 1
            return obj_fn(x)
        return wrapper

    start_time = time.time()

    if method_name == "Vanilla":
        hgle = HGLESampler(sampler, ansatz, H, strategy=DirectCompression())
    elif method_name == "HGLE(SVD)":
        hgle = HGLESampler(sampler, ansatz, H,
                          config=HGLEConfig(rank=8),
                          strategy=LeverageCompression())
    elif method_name == "HGLE(PB)":
        hgle = HGLESampler(sampler, ansatz, H, strategy=ParityBasisCompression())
    elif method_name == "AdaptiveHGLE":
        hgle = AdaptiveHGLE(sampler, ansatz, H,
                           config=AdaptiveConfig(use_multi_fidelity=True))
    elif method_name == "MF-HGLE":
        hgle = HGLESampler(sampler, ansatz, H,
                          strategy=AdaptiveMultiFidelityCompression(
                              svd_rank=8,
                              initial_weights=(0.5, 0.3, 0.2),
                          ))
    else:
        raise ValueError(f"Unknown method: {method_name}")

    obj_fn = tracked_objective(hgle)
    result = minimize(obj_fn, x0, method='Powell', options={'maxfev': max_iter})

    wall_time = time.time() - start_time

    # Get TRUE energy via Estimator (not HGLE approximation)
    true_energy = get_true_energy(result.x, ansatz, H, estimator)

    # Correct AR calculation
    cut_value = (total_weight - true_energy) / 2
    ar = cut_value / optimal_cut * 100

    return true_energy, cut_value, ar, n_fevals, wall_time


def run_experiments(
    n_seeds: int = 5,
    use_benchmark_instances: bool = True,
    output_path: str | None = None,
    verbose: bool = True,
) -> list[MethodResult]:
    """Run full experiment suite."""

    if not HAS_AER:
        raise RuntimeError("qiskit-aer required for this benchmark")

    backend = AerSimulator(method='statevector')
    sampler = BackendSamplerV2(backend=backend)
    estimator = AerEstimator()

    methods = ["Vanilla", "HGLE(SVD)", "HGLE(PB)", "AdaptiveHGLE", "MF-HGLE"]
    p = 3  # QAOA layers
    max_iter = 200

    # Load benchmark instances
    benchmark_dir = Path('/Users/sumanta/Github/public/QAOA-Parameter-Setting/instances/random_regular')

    graphs = []
    if use_benchmark_instances and benchmark_dir.exists():
        for reg in [3, 4, 5]:
            path = benchmark_dir / f'000_12nodes_random{reg}regular.json'
            if path.exists():
                n, edges = load_benchmark_instance(path)
                opt = compute_optimal_cut(n, edges)
                graphs.append((f"{reg}-regular", n, edges, opt))
    else:
        # Generate graphs
        for degree in [3, 4, 5]:
            n = 12
            edges = generate_regular_graph(n, degree, seed=42)
            opt = compute_optimal_cut(n, edges)
            graphs.append((f"{degree}-regular", n, edges, opt))

    results = []

    if verbose:
        print(f"=== HGLE Variants Benchmark (Correct AR Calculation) ===")
        print(f"p={p}, max_iter={max_iter}, seeds={n_seeds}")
        print(f"AR = cut_value / optimal_cut * 100")
        print(f"cut_value = (total_weight - ⟨H⟩) / 2")
        print("=" * 70)

    for graph_type, n, edges, optimal_cut in graphs:
        total_weight = sum(w for _, _, w in edges)
        H = create_zz_hamiltonian(n, edges)
        ansatz = QAOAAnsatz(H, reps=p).decompose(reps=3)

        if verbose:
            print(f"\n{graph_type} (n={n}, m={len(edges)}, optimal_cut={optimal_cut})")
            print("-" * 60)

        method_results = {m: [] for m in methods}

        for seed in range(n_seeds):
            for method in methods:
                try:
                    energy, cut, ar, fevals, wtime = run_method(
                        method, ansatz, H, sampler, estimator,
                        total_weight, optimal_cut, max_iter, seed
                    )

                    result = MethodResult(
                        method=method,
                        graph_type=graph_type,
                        n_qubits=n,
                        n_edges=len(edges),
                        seed=seed,
                        max_iter=max_iter,
                        final_energy=energy,
                        cut_value=cut,
                        optimal_cut=optimal_cut,
                        approximation_ratio=ar,
                        n_fevals=fevals,
                        wall_time=wtime,
                    )
                    results.append(result)
                    method_results[method].append(ar)
                except Exception as e:
                    if verbose:
                        print(f"  ERROR {method} seed={seed}: {e}")

        if verbose:
            print(f"{'Method':<20} {'Mean AR':>10} {'Best AR':>10} {'Std':>8} {'Gap':>10}")
            print("-" * 60)
            vanilla_mean = np.mean(method_results['Vanilla']) if method_results['Vanilla'] else 0
            for method in methods:
                if method_results[method]:
                    mean_ar = np.mean(method_results[method])
                    best_ar = np.max(method_results[method])
                    std_ar = np.std(method_results[method])
                    gap = mean_ar - vanilla_mean
                    symbol = "✓" if gap > 1 else ""
                    print(f"{method:<20} {mean_ar:>9.1f}% {best_ar:>9.1f}% {std_ar:>7.1f}% {gap:>+9.1f}% {symbol}")

    if output_path:
        with open(output_path, 'w') as f:
            json.dump([asdict(r) for r in results], f, indent=2)
        if verbose:
            print(f"\nResults saved to {output_path}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Benchmark HGLE variants")
    parser.add_argument("--seeds", type=int, default=5, help="Number of random seeds")
    parser.add_argument("--output", type=str, default=None, help="Output JSON file")
    parser.add_argument("--generated", action="store_true", help="Use generated graphs instead of benchmark instances")
    args = parser.parse_args()

    output = args.output or "experiments/hgle_variants_results.json"
    run_experiments(
        n_seeds=args.seeds,
        use_benchmark_instances=not args.generated,
        output_path=output,
        verbose=True,
    )


if __name__ == "__main__":
    main()
