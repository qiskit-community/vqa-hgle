"""Comprehensive HGLE benchmark across graph types and sizes.

Tests:
- Graph types: Random Regular (3,4,5-regular), Heavy Hex, Erdős-Rényi
- Sizes: n=12, 16, 20
- Methods: Vanilla, HGLE(SVD), HGLE(PB), AdaptiveHGLE, MF-HGLE

Metrics:
- Approximation Ratio (AR) = cut_value / optimal_cut * 100
- Total function evaluations (compute cost)

Run:
    python experiments/benchmark_hgle_comprehensive.py --seeds 3
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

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

warnings.filterwarnings("ignore")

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
# Graph Generation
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
    if n > 22:
        raise ValueError(f"Brute force too slow for n={n}")
    best_cut = 0
    for bits in range(2**n):
        cut = sum(w for i, j, w in edges if ((bits >> i) & 1) != ((bits >> j) & 1))
        best_cut = max(best_cut, cut)
    return best_cut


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

    # Fallback
    edges = set()
    for i in range(n):
        edges.add((i, (i + 1) % n))
    while len(edges) < n * degree // 2:
        u, v = rng.integers(0, n, size=2)
        if u != v:
            edges.add((min(u, v), max(u, v)))
    return [(i, j, 1.0) for i, j in edges]


def generate_heavy_hex_graph(n_target: int, seed: int = 42) -> tuple[int, list[tuple[int, int, float]]]:
    """Generate Heavy Hex topology closest to target size.

    Heavy Hex pattern: rows of connected nodes with alternating vertical connections.
    """
    # Find rows/cols that give closest to n_target
    best_config = (2, 4)
    best_diff = abs(8 - n_target)

    for rows in range(2, 10):
        for cols in range(3, 15):
            n = rows * cols
            if abs(n - n_target) < best_diff:
                best_diff = abs(n - n_target)
                best_config = (rows, cols)

    rows, cols = best_config
    n = rows * cols
    edges = []

    for r in range(rows):
        for c in range(cols):
            node = r * cols + c
            # Horizontal
            if c < cols - 1:
                edges.append((node, node + 1, 1.0))
            # Vertical (alternating pattern for heavy hex)
            if r < rows - 1 and c % 2 == r % 2:
                edges.append((node, node + cols, 1.0))

    return n, edges


def generate_erdos_renyi_graph(n: int, p: float = 0.3, seed: int = 42) -> list[tuple[int, int, float]]:
    """Generate Erdős-Rényi random graph G(n, p)."""
    rng = np.random.default_rng(seed)
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                edges.append((i, j, 1.0))

    # Ensure connectivity
    if len(edges) < n - 1:
        for i in range(n - 1):
            if not any(e[0] == i and e[1] == i+1 for e in edges):
                edges.append((i, i + 1, 1.0))

    return edges


# =============================================================================
# Experiment Runner
# =============================================================================

@dataclass
class Result:
    method: str
    graph_type: str
    n_qubits: int
    n_edges: int
    seed: int
    optimal_cut: float
    cut_value: float
    approximation_ratio: float
    n_fevals: int
    wall_time: float
    kappa_r: float  # Residual fraction (compression quality)
    rank: int  # Compression rank used


def get_true_energy(params, ansatz, H, estimator):
    """Get actual expectation value via Estimator."""
    bound_circuit = ansatz.assign_parameters(params)
    pub = (bound_circuit, [H])
    job = estimator.run([pub])
    result = job.result()[0]
    return float(result.data.evs[0])


def run_single(method_name, ansatz, H, sampler, estimator, total_weight, optimal_cut, max_iter, seed):
    """Run single optimization."""
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(-np.pi, np.pi, ansatz.num_parameters)
    n_fevals = 0
    kappa_r_values = []
    rank_values = []

    def tracked(fn, hgle_obj):
        def wrapper(x):
            nonlocal n_fevals
            n_fevals += 1
            val = fn(x)
            # Capture compression metrics from history
            if hasattr(hgle_obj, 'history') and hgle_obj.history:
                last_eval = hgle_obj.history[-1]
                if hasattr(last_eval, 'compression') and last_eval.compression:
                    kappa_r_values.append(last_eval.compression.kappa_r)
                    rank_values.append(last_eval.compression.rank)
            return val
        return wrapper

    start = time.time()

    if method_name == "Vanilla":
        obj = HGLESampler(sampler, ansatz, H, strategy=DirectCompression())
    elif method_name == "HGLE(SVD)":
        obj = HGLESampler(sampler, ansatz, H, config=HGLEConfig(rank=8), strategy=LeverageCompression())
    elif method_name == "HGLE(PB)":
        obj = HGLESampler(sampler, ansatz, H, strategy=ParityBasisCompression())
    elif method_name == "AdaptiveHGLE":
        obj = AdaptiveHGLE(sampler, ansatz, H, config=AdaptiveConfig(use_multi_fidelity=True))
    elif method_name == "MF-HGLE":
        obj = HGLESampler(sampler, ansatz, H,
                        strategy=AdaptiveMultiFidelityCompression(svd_rank=8, initial_weights=(0.5, 0.3, 0.2)))
    else:
        raise ValueError(f"Unknown method: {method_name}")

    result = minimize(tracked(obj, obj), x0, method='Powell', options={'maxfev': max_iter})
    wall_time = time.time() - start

    true_energy = get_true_energy(result.x, ansatz, H, estimator)
    cut_value = (total_weight - true_energy) / 2
    ar = cut_value / optimal_cut * 100

    # Average compression metrics
    avg_kappa_r = np.mean(kappa_r_values) if kappa_r_values else 0.0
    avg_rank = int(np.mean(rank_values)) if rank_values else 0

    return cut_value, ar, n_fevals, wall_time, avg_kappa_r, avg_rank


def run_experiments(n_seeds: int = 3, verbose: bool = True):
    """Run comprehensive experiments."""

    if not HAS_AER:
        raise RuntimeError("qiskit-aer required")

    backend = AerSimulator(method='statevector')
    sampler = BackendSamplerV2(backend=backend)
    estimator = AerEstimator()

    methods = ["Vanilla", "HGLE(SVD)", "HGLE(PB)", "AdaptiveHGLE", "MF-HGLE"]
    p = 3
    max_iter = 200

    # Build graph configurations
    graphs = []

    # Random Regular graphs
    for n in [12, 16]:
        for degree in [3, 4]:
            if n * degree % 2 == 0:
                edges = generate_regular_graph(n, degree, seed=42)
                try:
                    opt = compute_optimal_cut(n, edges)
                    graphs.append((f"{degree}-regular", n, edges, opt))
                except ValueError:
                    pass

    # Heavy Hex graphs
    for n_target in [12, 16]:
        n, edges = generate_heavy_hex_graph(n_target, seed=42)
        try:
            opt = compute_optimal_cut(n, edges)
            graphs.append((f"heavy-hex", n, edges, opt))
        except ValueError:
            pass

    # Erdős-Rényi graphs
    for n in [12, 16]:
        edges = generate_erdos_renyi_graph(n, p=0.3, seed=42)
        try:
            opt = compute_optimal_cut(n, edges)
            graphs.append((f"erdos-renyi", n, edges, opt))
        except ValueError:
            pass

    results = []

    if verbose:
        print("=" * 90)
        print("COMPREHENSIVE HGLE BENCHMARK")
        print(f"p={p}, max_iter={max_iter}, seeds={n_seeds}")
        print("=" * 90)

    for graph_type, n, edges, optimal_cut in graphs:
        total_weight = sum(w for _, _, w in edges)
        H = create_zz_hamiltonian(n, edges)
        ansatz = QAOAAnsatz(H, reps=p).decompose(reps=3)

        if verbose:
            print(f"\n{graph_type} (n={n}, m={len(edges)}, optimal={optimal_cut})")
            print("-" * 80)

        method_data = {m: {'ar': [], 'fevals': [], 'time': [], 'kappa_r': [], 'rank': []} for m in methods}

        for seed in range(n_seeds):
            for method in methods:
                try:
                    cut, ar, fevals, wtime, kappa_r, rank = run_single(
                        method, ansatz, H, sampler, estimator,
                        total_weight, optimal_cut, max_iter, seed
                    )
                    method_data[method]['ar'].append(ar)
                    method_data[method]['fevals'].append(fevals)
                    method_data[method]['time'].append(wtime)
                    method_data[method]['kappa_r'].append(kappa_r)
                    method_data[method]['rank'].append(rank)

                    results.append(Result(
                        method=method, graph_type=graph_type, n_qubits=n,
                        n_edges=len(edges), seed=seed, optimal_cut=optimal_cut,
                        cut_value=cut, approximation_ratio=ar,
                        n_fevals=fevals, wall_time=wtime,
                        kappa_r=kappa_r, rank=rank
                    ))
                except Exception as e:
                    if verbose:
                        print(f"  ERROR {method} seed={seed}: {e}")

        if verbose:
            print(f"{'Method':<15} {'Mean AR':>10} {'Std':>8} {'Fevals':>8} {'κ_r':>8} {'Rank':>6} {'Gap':>10}")
            print("-" * 80)
            vanilla_ar = np.mean(method_data['Vanilla']['ar']) if method_data['Vanilla']['ar'] else 0
            for method in methods:
                if method_data[method]['ar']:
                    mean_ar = np.mean(method_data[method]['ar'])
                    std_ar = np.std(method_data[method]['ar'])
                    mean_fev = np.mean(method_data[method]['fevals'])
                    mean_kappa = np.mean(method_data[method]['kappa_r'])
                    mean_rank = np.mean(method_data[method]['rank'])
                    gap = mean_ar - vanilla_ar
                    sym = "✓" if gap > 1 else ""
                    print(f"{method:<15} {mean_ar:>9.1f}% {std_ar:>7.1f}% {mean_fev:>7.0f} {mean_kappa:>7.3f} {mean_rank:>5.0f} {gap:>+9.1f}% {sym}")

    return results


def analyze_results(results: list[Result]):
    """Analyze and summarize results."""

    from collections import defaultdict

    print("\n" + "=" * 100)
    print("SUMMARY BY GRAPH TYPE AND SIZE")
    print("=" * 100)

    # Group by graph type and size
    grouped = defaultdict(lambda: defaultdict(list))
    for r in results:
        key = (r.graph_type, r.n_qubits)
        grouped[key][r.method].append(r)

    # Print summary table
    print(f"\n{'Graph':<12} {'n':>3} {'Method':<15} {'Mean AR':>9} {'Fevals':>8} {'κ_r':>7} {'Rank':>5} {'Gap':>9}")
    print("-" * 85)

    for (graph_type, n), methods_data in sorted(grouped.items()):
        vanilla_ar = np.mean([r.approximation_ratio for r in methods_data.get('Vanilla', [])]) if methods_data.get('Vanilla') else 0

        for method in ["Vanilla", "HGLE(SVD)", "HGLE(PB)", "AdaptiveHGLE", "MF-HGLE"]:
            if method in methods_data:
                mean_ar = np.mean([r.approximation_ratio for r in methods_data[method]])
                mean_fev = np.mean([r.n_fevals for r in methods_data[method]])
                mean_kappa = np.mean([r.kappa_r for r in methods_data[method]])
                mean_rank = np.mean([r.rank for r in methods_data[method]])
                gap = mean_ar - vanilla_ar
                sym = "✓" if gap > 1 else ""
                print(f"{graph_type:<12} {n:>3} {method:<15} {mean_ar:>8.1f}% {mean_fev:>7.0f} {mean_kappa:>6.3f} {mean_rank:>5.0f} {gap:>+8.1f}% {sym}")
        print()

    # Overall summary
    print("\n" + "=" * 100)
    print("OVERALL PERFORMANCE (averaged across all graphs)")
    print("=" * 100)

    method_overall = defaultdict(lambda: {'ar': [], 'fevals': [], 'kappa_r': [], 'rank': []})
    for r in results:
        method_overall[r.method]['ar'].append(r.approximation_ratio)
        method_overall[r.method]['fevals'].append(r.n_fevals)
        method_overall[r.method]['kappa_r'].append(r.kappa_r)
        method_overall[r.method]['rank'].append(r.rank)

    vanilla_overall = np.mean(method_overall['Vanilla']['ar']) if method_overall['Vanilla']['ar'] else 0

    print(f"\n{'Method':<15} {'Mean AR':>10} {'Std AR':>8} {'Fevals':>8} {'κ_r (residual)':>14} {'Rank':>6} {'Gap':>10}")
    print("-" * 85)
    for method in ["Vanilla", "HGLE(SVD)", "HGLE(PB)", "AdaptiveHGLE", "MF-HGLE"]:
        if method in method_overall and method_overall[method]['ar']:
            mean_ar = np.mean(method_overall[method]['ar'])
            std_ar = np.std(method_overall[method]['ar'])
            mean_fev = np.mean(method_overall[method]['fevals'])
            mean_kappa = np.mean(method_overall[method]['kappa_r'])
            mean_rank = np.mean(method_overall[method]['rank'])
            gap = mean_ar - vanilla_overall
            sym = "✓" if gap > 1 else ""
            print(f"{method:<15} {mean_ar:>9.1f}% {std_ar:>7.1f}% {mean_fev:>7.0f} {mean_kappa:>13.3f} {mean_rank:>5.0f} {gap:>+9.1f}% {sym}")

    print("\n" + "-" * 85)
    print("κ_r = residual fraction (lower is better compression quality)")
    print("Rank = effective compression rank used")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--output", type=str, default="experiments/comprehensive_results.json")
    args = parser.parse_args()

    results = run_experiments(n_seeds=args.seeds, verbose=True)
    analyze_results(results)

    # Save results
    with open(args.output, 'w') as f:
        json.dump([asdict(r) for r in results], f, indent=2)
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
