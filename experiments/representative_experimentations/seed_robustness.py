#!/usr/bin/env python3
"""Seed/restart-robustness sub-experiment: does solution quality depend on a
lucky random initialization?

Fixes one or more representative MaxCut instances and runs a small method
subset across multiple random seeds (varying only x0's RNG seed, matching
run_method's `seed` argument), reporting AR mean/std per method. This is
the key robustness statistic the single-seed main sweeps cannot provide.

Also includes HGLE+QFI-TrustRegion specifically to test whether the
axis-model mismatch (see common.py's HGLE+QFI-TrustRegion branch and
qiskit_addon_hgle.AxisModelMismatchError) fires consistently across seeds,
or only for particular unlucky initializations -- i.e. whether it is a
robustness problem or a fundamental applicability gap. (It is expected to
fire on every seed, since the mismatch is a property of the ansatz
structure, not the particular point evaluated -- this experiment verifies
that expectation empirically rather than assuming it.)
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np

from common import (
    GRAPH_TYPES,
    TimeBudget,
    build_system,
    find_instance_path,
    load_optimal_maxcut,
    parse_instance_file,
    run_method,
)

SEED_METHODS = ["VanillaQAOA", "HGLE-SVD", "HGLE+QFI-TrustRegion"]
SEED_INSTANCES = [
    ("erdos_renyi", 12),
    ("random_regular", 12),
]
N_SEEDS = 5
BASE_SEED = 1000


def main(
    output_dir: Path,
    depth: int,
    shots: int,
    maxiter: int,
    tr_max_iterations: int,
    time_budget_seconds: float | None,
):
    budget = TimeBudget(time_budget_seconds)
    seeds = [BASE_SEED + i for i in range(N_SEEDS)]

    records = []

    for graph_type, n_qubits in SEED_INSTANCES:
        variant = GRAPH_TYPES[graph_type]
        inst_path = find_instance_path(graph_type, n_qubits, variant)
        actual_n, edges = parse_instance_file(inst_path)
        system = build_system("maxcut", actual_n, edges)
        optimal_value = load_optimal_maxcut(inst_path) or (sum(w for _, _, w in edges) / 2)

        print(f"\n=== seed robustness, {graph_type} {actual_n}q, optimal_cut={optimal_value} ===")

        for method in SEED_METHODS:
            ars = []
            for seed in seeds:
                if budget.expired():
                    print(f"  [{method}, seed={seed}]: SKIPPED (time budget exhausted)")
                    continue

                print(f"  [{method}, seed={seed}]...", end=" ", flush=True)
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
                    mismatch = stats.get("axis_model_mismatch", False)
                    ars.append(best_ar)

                    records.append(
                        {
                            "graph_type": graph_type,
                            "n_qubits": actual_n,
                            "method": method,
                            "seed": seed,
                            "best_ar": best_ar,
                            "mean_ar": mean_ar,
                            "n_circuit_evals": stats["n_circuit_evals"],
                            "duration": stats["duration"],
                            "axis_model_mismatch": mismatch,
                        }
                    )
                    mismatch_note = " [AXIS MODEL MISMATCH]" if mismatch else ""
                    print(f"best_ar={best_ar:.1f}% ({stats['duration']:.1f}s){mismatch_note}")

                except Exception as e:
                    print(f"ERROR: {e}")

            if ars:
                print(
                    f"  -> {method} @ {graph_type}{actual_n}: "
                    f"mean_ar={np.mean(ars):.1f}%, std_ar={np.std(ars):.1f}% over {len(ars)} seeds"
                )

    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_file = output_dir / f"seed_robustness_{timestamp}.json"
    with open(out_file, "w") as f:
        json.dump(records, f, indent=2)

    print(f"\nSaved {len(records)} records to {out_file}")
    print(f"Total time: {budget.elapsed() / 60:.1f} minutes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed/restart robustness sub-experiment")
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--shots", type=int, default=1024)
    parser.add_argument("--maxiter", type=int, default=40)
    parser.add_argument("--tr_max_iterations", type=int, default=20)
    parser.add_argument("--time_budget", type=float, default=None, help="Wall-clock cutoff in seconds")
    args = parser.parse_args()

    main(
        output_dir=Path(args.output_dir),
        depth=args.depth,
        shots=args.shots,
        maxiter=args.maxiter,
        tr_max_iterations=args.tr_max_iterations,
        time_budget_seconds=args.time_budget,
    )
