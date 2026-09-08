#!/usr/bin/env python3
"""Shots-sensitivity sub-experiment: how per-evaluation shot count affects
solution quality and energy-estimate variance, for a small set of
representative methods on one fixed MaxCut instance.

Fixes a 12-qubit Erdos-Renyi MaxCut instance and sweeps shots in
{256, 512, 1024, 2048, 4096} for VanillaQAOA, HGLE-SVD, and AdaptiveHGLE,
reporting best/mean AR and tail energy-estimate variance per shot count.
Small and cheap by design: reuses common.py's run_method with the shot
count as the only varying axis, so it fits easily in the report-generation
buffer rather than needing its own dedicated slice of the 3-hour budget.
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

FIXED_N_QUBITS = 12
SHOTS_METHODS = ["VanillaQAOA", "HGLE-SVD", "AdaptiveHGLE"]
SHOTS_VALUES = [256, 512, 1024, 2048, 4096]


def main(output_dir: Path, depth: int, seed: int, maxiter: int, tr_max_iterations: int, time_budget_seconds: float | None):
    budget = TimeBudget(time_budget_seconds)

    inst_path = find_instance_path("erdos_renyi", FIXED_N_QUBITS, GRAPH_TYPES["erdos_renyi"])
    actual_n, edges = parse_instance_file(inst_path)
    system = build_system("maxcut", actual_n, edges)
    optimal_value = load_optimal_maxcut(inst_path) or (sum(w for _, _, w in edges) / 2)

    print(f"=== shots sensitivity, maxcut {actual_n}q, optimal_cut={optimal_value} ===")
    print(f"Methods: {SHOTS_METHODS}")
    print(f"Shots: {SHOTS_VALUES}")

    records = []

    for shots in SHOTS_VALUES:
        for method in SHOTS_METHODS:
            if budget.expired():
                print(f"  [{shots} shots] {method}: SKIPPED (time budget exhausted)")
                continue

            print(f"  [{shots} shots] {method}...", end=" ", flush=True)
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
                best_ar = min(stats["best_value"] / optimal_value, 1.0) * 100
                mean_ar = min(stats["mean_value"] / optimal_value, 1.0) * 100

                energy_arr = np.asarray(stats["energy_history"], dtype=np.float64)
                tail = energy_arr[-10:] if len(energy_arr) >= 10 else energy_arr
                energy_variance = float(np.var(tail)) if len(tail) > 1 else 0.0

                records.append(
                    {
                        "shots": shots,
                        "method": method,
                        "n_qubits": actual_n,
                        "best_ar": best_ar,
                        "mean_ar": mean_ar,
                        "n_circuit_evals": stats["n_circuit_evals"],
                        "duration": stats["duration"],
                        "energy_variance": energy_variance,
                        "seed": seed,
                    }
                )
                print(f"best_ar={best_ar:.1f}%, energy_var={energy_variance:.4f} ({stats['duration']:.1f}s)")

            except Exception as e:
                print(f"ERROR: {e}")

    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_file = output_dir / f"shots_sensitivity_{timestamp}.json"
    with open(out_file, "w") as f:
        json.dump(records, f, indent=2)

    print(f"\nSaved {len(records)} records to {out_file}")
    print(f"Total time: {budget.elapsed() / 60:.1f} minutes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Shots sensitivity sub-experiment")
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--maxiter", type=int, default=40)
    parser.add_argument("--tr_max_iterations", type=int, default=20)
    parser.add_argument("--time_budget", type=float, default=None, help="Wall-clock cutoff in seconds")
    args = parser.parse_args()

    main(
        output_dir=Path(args.output_dir),
        depth=args.depth,
        seed=args.seed,
        maxiter=args.maxiter,
        tr_max_iterations=args.tr_max_iterations,
        time_budget_seconds=args.time_budget,
    )
