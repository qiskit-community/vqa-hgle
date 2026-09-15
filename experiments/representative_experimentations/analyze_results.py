#!/usr/bin/env python3
"""Consolidate sweep + noise-robustness JSON outputs into tables and figures.

Reads every maxcut_sweep_*.json, mis_sweep_*.json, noise_robustness_*.json,
and shots_sensitivity_*.json in the results directory (using the most recent
file of each kind unless --all is passed), and writes:
  - scaling_table.csv (AR / time / evals vs n_qubits, per method, per problem)
  - noise_table.csv (AR / energy_variance vs noise level, per method, per problem)
  - shots_table.csv (AR / energy_variance vs shot count, per method)
  - scaling_ar.png, scaling_time.png, noise_degradation.png, shots_sensitivity.png
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from collections import defaultdict
from pathlib import Path


def load_latest(results_dir: Path, prefix: str, load_all: bool) -> list[dict]:
    files = sorted(glob.glob(str(results_dir / f"{prefix}_*.json")))
    if not files:
        return []
    targets = files if load_all else [files[-1]]
    records = []
    for f in targets:
        with open(f) as fh:
            records.extend(json.load(fh))
    return records


def write_scaling_table(records: list[dict], out_path: Path):
    if not records:
        print(f"  no scaling records, skipping {out_path.name}")
        return

    fieldnames = [
        "problem", "method", "graph_type", "n_qubits", "instance",
        "best_ar", "mean_ar", "n_circuit_evals", "duration", "optimal_value",
        "axis_model_mismatch",
    ]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in sorted(records, key=lambda r: (r["problem"], r["n_qubits"], r["method"])):
            writer.writerow({k: r.get(k, False) for k in fieldnames})
    print(f"  wrote {out_path} ({len(records)} rows)")


def write_seed_table(records: list[dict], out_path: Path):
    if not records:
        print(f"  no seed-robustness records, skipping {out_path.name}")
        return

    fieldnames = [
        "graph_type", "n_qubits", "method", "seed",
        "best_ar", "mean_ar", "n_circuit_evals", "duration", "axis_model_mismatch",
    ]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in sorted(records, key=lambda r: (r["graph_type"], r["n_qubits"], r["method"], r["seed"])):
            writer.writerow({k: r.get(k, False) for k in fieldnames})
    print(f"  wrote {out_path} ({len(records)} rows)")

    print("\n  Seed-robustness summary (mean +/- std AR across seeds, mismatch rate):")
    by_group: dict[tuple[str, int, str], list[dict]] = defaultdict(list)
    for r in records:
        by_group[(r["graph_type"], r["n_qubits"], r["method"])].append(r)
    for (graph_type, n_qubits, method), group in sorted(by_group.items()):
        ars = [r["best_ar"] for r in group]
        mean, std = _mean_std(ars)
        mismatches = sum(1 for r in group if r.get("axis_model_mismatch", False))
        mismatch_note = f", mismatch={mismatches}/{len(group)}" if mismatches else ""
        print(
            f"    {graph_type}{n_qubits} / {method}: "
            f"AR={mean:.1f}%+/-{std:.1f}% over {len(group)} seeds{mismatch_note}"
        )


def write_noise_table(records: list[dict], out_path: Path):
    if not records:
        print(f"  no noise records, skipping {out_path.name}")
        return

    fieldnames = [
        "problem", "method", "noise_level", "n_qubits",
        "best_ar", "mean_ar", "n_circuit_evals", "energy_variance",
    ]
    order = {"ideal": 0, "light": 1, "moderate": 2}
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in sorted(records, key=lambda r: (r["problem"], r["method"], order.get(r["noise_level"], 99))):
            writer.writerow({k: r[k] for k in fieldnames})
    print(f"  wrote {out_path} ({len(records)} rows)")


def write_shots_table(records: list[dict], out_path: Path):
    if not records:
        print(f"  no shots records, skipping {out_path.name}")
        return

    fieldnames = ["method", "shots", "n_qubits", "best_ar", "mean_ar", "n_circuit_evals", "duration", "energy_variance"]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in sorted(records, key=lambda r: (r["method"], r["shots"])):
            writer.writerow({k: r[k] for k in fieldnames})
    print(f"  wrote {out_path} ({len(records)} rows)")


def plot_shots(records: list[dict], out_dir: Path):
    if not records:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not available, skipping shots plot")
        return

    by_method: dict[str, dict[int, dict]] = defaultdict(dict)
    for r in records:
        by_method[r["method"]][r["shots"]] = r

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for method, by_shots in sorted(by_method.items()):
        shots_sorted = sorted(by_shots.keys())
        ars = [by_shots[s]["mean_ar"] for s in shots_sorted]
        variances = [by_shots[s]["energy_variance"] for s in shots_sorted]
        axes[0].plot(shots_sorted, ars, marker="o", label=method)
        axes[1].plot(shots_sorted, variances, marker="o", label=method)

    axes[0].set_xlabel("Shots per evaluation")
    axes[0].set_ylabel("Average AR (%)")
    axes[0].set_xscale("log")
    axes[0].set_title("Solution quality vs shots")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3, which="both")

    axes[1].set_xlabel("Shots per evaluation")
    axes[1].set_ylabel("Tail energy-estimate variance")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_title("Energy-estimate variance vs shots")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3, which="both")

    fig.tight_layout()
    fig.savefig(out_dir / "shots_sensitivity.png", dpi=150)
    plt.close(fig)
    print("  wrote shots_sensitivity.png")


def _mean_std(values: list[float]) -> tuple[float, float]:
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return mean, var ** 0.5


def plot_scaling(records: list[dict], out_dir: Path):
    if not records:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not available, skipping scaling plots")
        return

    for problem in sorted({r["problem"] for r in records}):
        problem_records = [r for r in records if r["problem"] == problem]

        by_method: dict[str, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
        for r in problem_records:
            by_method[r["method"]][r["n_qubits"]].append(r)

        fig, ax = plt.subplots(figsize=(7, 5))
        for method, by_n in sorted(by_method.items()):
            sizes = sorted(by_n.keys())
            stats = [_mean_std([r["mean_ar"] for r in by_n[n]]) for n in sizes]
            ars = [s[0] for s in stats]
            errs = [s[1] for s in stats]
            line, = ax.plot(sizes, ars, marker="o", label=method)
            ax.errorbar(sizes, ars, yerr=errs, fmt="none", ecolor=line.get_color(),
                        elinewidth=1, capsize=3, alpha=0.6)
        ax.set_xlabel("n_qubits")
        ax.set_ylabel("Average AR (%)")
        ax.set_title(f"{problem}: approximation ratio vs problem size\n"
                     f"(error bars: $\\pm$1 std across graph instances)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / f"scaling_ar_{problem}.png", dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 5))
        for method, by_n in sorted(by_method.items()):
            sizes = sorted(by_n.keys())
            stats = [_mean_std([r["duration"] for r in by_n[n]]) for n in sizes]
            times = [s[0] for s in stats]
            errs = [s[1] for s in stats]
            line, = ax.plot(sizes, times, marker="o", label=method)
            ax.errorbar(sizes, times, yerr=errs, fmt="none", ecolor=line.get_color(),
                        elinewidth=1, capsize=3, alpha=0.6)
        ax.set_xlabel("n_qubits")
        ax.set_ylabel("Wall-clock time (s)")
        ax.set_yscale("log")
        ax.set_title(f"{problem}: optimization time vs problem size (log scale)\n"
                     f"(error bars: $\\pm$1 std across graph instances)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, which="both")
        fig.tight_layout()
        fig.savefig(out_dir / f"scaling_time_{problem}.png", dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 5))
        for method, by_n in sorted(by_method.items()):
            sizes = sorted(by_n.keys())
            stats = [_mean_std([r["n_circuit_evals"] for r in by_n[n]]) for n in sizes]
            evals = [s[0] for s in stats]
            errs = [s[1] for s in stats]
            line, = ax.plot(sizes, evals, marker="o", label=method)
            ax.errorbar(sizes, evals, yerr=errs, fmt="none", ecolor=line.get_color(),
                        elinewidth=1, capsize=3, alpha=0.6)
        ax.set_xlabel("n_qubits")
        ax.set_ylabel("Circuit evaluations")
        ax.set_yscale("log")
        ax.set_title(f"{problem}: circuit evaluations vs problem size (log scale)\n"
                     f"(error bars: $\\pm$1 std across graph instances)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, which="both")
        fig.tight_layout()
        fig.savefig(out_dir / f"scaling_evals_{problem}.png", dpi=150)
        plt.close(fig)

        print(f"  wrote scaling_ar_{problem}.png, scaling_time_{problem}.png, scaling_evals_{problem}.png")


def plot_noise(records: list[dict], out_dir: Path):
    if not records:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not available, skipping noise plot")
        return

    order = ["ideal", "light", "moderate"]

    for problem in sorted({r["problem"] for r in records}):
        problem_records = [r for r in records if r["problem"] == problem]
        by_method: dict[str, dict[str, float]] = defaultdict(dict)
        for r in problem_records:
            by_method[r["method"]][r["noise_level"]] = r["mean_ar"]

        fig, ax = plt.subplots(figsize=(7, 5))
        for method, by_level in sorted(by_method.items()):
            ys = [by_level.get(level, float("nan")) for level in order]
            ax.plot(order, ys, marker="o", label=method)
        ax.set_xlabel("Noise level")
        ax.set_ylabel("Average AR (%)")
        ax.set_title(f"{problem}: AR degradation under noise")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / f"noise_degradation_{problem}.png", dpi=150)
        plt.close(fig)
        print(f"  wrote noise_degradation_{problem}.png")


def main(results_dir: Path, load_all: bool):
    maxcut_records = load_latest(results_dir, "maxcut_sweep", load_all)
    mis_records = load_latest(results_dir, "mis_sweep", load_all)
    noise_records = load_latest(results_dir, "noise_robustness", load_all)
    shots_records = load_latest(results_dir, "shots_sensitivity", load_all)
    seed_records = load_latest(results_dir, "seed_robustness", load_all)

    scaling_records = maxcut_records + mis_records

    print("Writing tables...")
    write_scaling_table(scaling_records, results_dir / "scaling_table.csv")
    write_noise_table(noise_records, results_dir / "noise_table.csv")
    write_shots_table(shots_records, results_dir / "shots_table.csv")
    write_seed_table(seed_records, results_dir / "seed_table.csv")

    mismatched = [r for r in scaling_records if r.get("axis_model_mismatch")]
    if mismatched:
        print(
            f"\n  NOTE: {len(mismatched)}/{len(scaling_records)} scaling records are flagged "
            f"axis_model_mismatch=True (HGLE+QFI-TrustRegion on QAOA) -- their AR/eval-count "
            f"figures are not a meaningful head-to-head comparison; see README for the verdict."
        )

    print("Writing figures...")
    plot_scaling(scaling_records, results_dir)
    plot_noise(noise_records, results_dir)
    plot_shots(shots_records, results_dir)

    print("\nDone.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze representative-experimentations results")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--all", action="store_true", help="Load all matching JSON files, not just the latest")
    args = parser.parse_args()

    main(Path(args.results_dir), args.all)
