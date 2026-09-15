#!/usr/bin/env python3
"""MaxCut scaling sweep: 6 methods x 5 sizes x 2 graph types.

Builds each instance via MaxCutSystem (qiskit_addon_hgle.systems.maxcut),
runs all six methods from common.py, and computes AR against the
brute-force/reference optimal cut in QAOA-Parameter-Setting's minmax_cuts.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

from common import (
    GRAPH_TYPES,
    INSTANCE_SIZES,
    METHOD_NAMES,
    BenchmarkResult,
    TimeBudget,
    build_system,
    find_instance_path,
    load_optimal_maxcut,
    parse_instance_file,
    run_method,
    save_results,
)


def main(
    output_dir: Path,
    depth: int,
    seed: int,
    shots: int,
    maxiter: int,
    tr_max_iterations: int,
    time_budget_seconds: float | None,
    max_qubits: int | None,
    skip_methods: list[str],
):
    budget = TimeBudget(time_budget_seconds)
    methods = [m for m in METHOD_NAMES if m not in skip_methods]
    sizes = [s for s in INSTANCE_SIZES if max_qubits is None or s <= max_qubits]

    results: list[BenchmarkResult] = []
    total_runs = len(sizes) * len(GRAPH_TYPES) * len(methods)
    run_count = 0

    print("MaxCut Representative Sweep")
    print("=" * 60)
    print(f"Sizes: {sizes}")
    print(f"Graph types: {list(GRAPH_TYPES.keys())}")
    print(f"Methods: {methods}")
    print(f"Total runs: {total_runs}")
    print(f"Time budget: {time_budget_seconds}s" if time_budget_seconds else "Time budget: none")
    print()

    for n_qubits in sizes:
        for graph_type, variant in GRAPH_TYPES.items():
            try:
                inst_path = find_instance_path(graph_type, n_qubits, variant)
            except FileNotFoundError as e:
                print(f"  SKIP ({graph_type}, {n_qubits}q): {e}")
                continue

            actual_n, edges = parse_instance_file(inst_path)
            system = build_system("maxcut", actual_n, edges)
            optimal_value = load_optimal_maxcut(inst_path)
            if optimal_value is None:
                optimal_value = sum(w for _, _, w in edges) / 2

            print(f"\n=== {graph_type} {actual_n}q ({inst_path.name}), optimal_cut={optimal_value} ===")

            for method in methods:
                run_count += 1
                if budget.expired():
                    print(f"  [{run_count}/{total_runs}] {method}: SKIPPED (time budget exhausted)")
                    continue

                print(
                    f"  [{run_count}/{total_runs}] {method} "
                    f"(elapsed {budget.elapsed():.0f}s)...",
                    end=" ",
                    flush=True,
                )
                try:
                    stats = run_method(
                        method=method,
                        system=system,
                        problem="maxcut",
                        n_qubits=actual_n,
                        depth=depth,
                        seed=seed,
                        shots=shots,
                        maxiter=maxiter,
                        tr_max_iterations=tr_max_iterations,
                    )
                    best_ar = min(stats["best_value"] / optimal_value, 1.0) * 100 if optimal_value else 0.0
                    mean_ar = min(stats["mean_value"] / optimal_value, 1.0) * 100 if optimal_value else 0.0

                    result = BenchmarkResult(
                        method=method,
                        problem="maxcut",
                        graph_type=graph_type,
                        instance=inst_path.stem,
                        n_qubits=actual_n,
                        depth=depth,
                        best_ar=best_ar,
                        mean_ar=mean_ar,
                        best_value=stats["best_value"],
                        mean_value=stats["mean_value"],
                        optimal_value=optimal_value,
                        n_circuit_evals=stats["n_circuit_evals"],
                        energy_history=stats["energy_history"],
                        duration=stats["duration"],
                        seed=seed,
                        axis_model_mismatch=stats.get("axis_model_mismatch", False),
                    )
                    results.append(result)
                    mismatch_note = " [AXIS MODEL MISMATCH]" if result.axis_model_mismatch else ""
                    print(
                        f"best={best_ar:.1f}%, mean={mean_ar:.1f}% "
                        f"({stats['duration']:.1f}s){mismatch_note}"
                    )

                except Exception as e:
                    print(f"ERROR: {e}")

    out_file = save_results(results, output_dir, "maxcut_sweep")
    print(f"\nSaved {len(results)} results to {out_file}")
    print(f"Total time: {budget.elapsed() / 60:.1f} minutes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MaxCut representative sweep")
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shots", type=int, default=1024)
    parser.add_argument("--maxiter", type=int, default=80)
    parser.add_argument("--tr_max_iterations", type=int, default=40)
    parser.add_argument("--time_budget", type=float, default=None, help="Wall-clock cutoff in seconds")
    parser.add_argument("--max_qubits", type=int, default=None, help="Skip instances above this size")
    parser.add_argument(
        "--skip_methods", type=str, nargs="*", default=[], help="Method names to skip entirely"
    )
    args = parser.parse_args()

    main(
        output_dir=Path(args.output_dir),
        depth=args.depth,
        seed=args.seed,
        shots=args.shots,
        maxiter=args.maxiter,
        tr_max_iterations=args.tr_max_iterations,
        time_budget_seconds=args.time_budget,
        max_qubits=args.max_qubits,
        skip_methods=args.skip_methods,
    )
