"""Compare CRVG vs. COBYLA vs. SPSA on an HGLE-wrapped QAOA MaxCut objective.

Standalone benchmark script (not part of the pytest suite). Matches all
three optimizers by objective-evaluation budget and reports the best
energy found, plus how close each gets to the true ground-state energy
of the cost Hamiltonian (via brute-force diagonalization, feasible at
this qubit count).
"""

from __future__ import annotations

import numpy as np
from qiskit.circuit.library import QAOAAnsatz
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import SparsePauliOp

from qiskit_addon_hgle import CRVGConfig, CRVGTrustRegion, HGLEConfig, HGLESampler


def build_maxcut_hamiltonian(edges, n_qubits):
    pauli_list = []
    for i, j in edges:
        z = ["I"] * n_qubits
        z[n_qubits - 1 - i] = "Z"
        z[n_qubits - 1 - j] = "Z"
        pauli_list.append(("".join(z), 0.5))
    return SparsePauliOp.from_list(pauli_list)


def true_ground_state_energy(cost_op):
    mat = cost_op.to_matrix()
    return float(np.min(np.real(np.linalg.eigvalsh(mat))))


def spsa_diminishing(objective, x0, n_evals, a=0.1, c=0.1, alpha=0.602, gamma=0.101, seed=0):
    """Standard SPSA with a diminishing gain sequence (Spall 1998)."""
    rng = np.random.default_rng(seed)
    n = len(x0)
    theta = x0.copy()
    best_x, best_f = theta.copy(), objective(theta)
    nfev = 1
    k = 0
    while nfev + 2 <= n_evals:
        k += 1
        ak = a / (k**alpha)
        ck = c / (k**gamma)
        delta = rng.choice([-1.0, 1.0], size=n)
        f_plus = objective(theta + ck * delta)
        f_minus = objective(theta - ck * delta)
        nfev += 2
        ghat = (f_plus - f_minus) / (2 * ck) * delta
        theta = theta - ak * ghat
        f_theta = objective(theta)
        nfev += 1
        if f_theta < best_f:
            best_f = f_theta
            best_x = theta.copy()
    return best_x, best_f, nfev


def cobyla_run(objective, x0, n_evals):
    from scipy.optimize import minimize

    history = {"best": np.inf}

    def tracked(x):
        v = objective(x)
        if v < history["best"]:
            history["best"] = v
        return v

    result = minimize(tracked, x0, method="COBYLA", options={"maxiter": n_evals, "rhobeg": 0.5})
    return result.x, min(result.fun, history["best"]), result.nfev


def crvg_run(objective, x0, n_evals, n_params):
    config = CRVGConfig(max_iterations=n_evals, learning_rate=0.05, epsilon=0.05)
    crvg = CRVGTrustRegion(objective, n_params=n_params, config=config)
    result = crvg.minimize(x0)
    return result.optimal_params, result.optimal_value, result.n_iterations


def main():
    np.random.seed(0)

    # 6-node cycle graph MaxCut -> 6-parameter QAOA (p=3), small enough for
    # exact diagonalization to give a ground-truth reference energy.
    n_qubits = 6
    edges = [(i, (i + 1) % n_qubits) for i in range(n_qubits)]
    cost_op = build_maxcut_hamiltonian(edges, n_qubits)
    ground_energy = true_ground_state_energy(cost_op)

    ansatz = QAOAAnsatz(cost_op, reps=3, flatten=True)
    n_params = ansatz.num_parameters
    sampler = StatevectorSampler()

    n_evals_budget = 600
    n_trials = 8

    results = {"CRVG": [], "COBYLA": [], "SPSA": []}

    for trial in range(n_trials):
        x0 = np.random.uniform(-np.pi, np.pi, n_params)

        hgle_sampler_crvg = HGLESampler(sampler, ansatz, cost_op, config=HGLEConfig(track_diagnostics=False))
        _, f_crvg, nfev_crvg = crvg_run(hgle_sampler_crvg, x0, n_evals_budget, n_params)

        hgle_sampler_cobyla = HGLESampler(sampler, ansatz, cost_op, config=HGLEConfig(track_diagnostics=False))
        _, f_cobyla, nfev_cobyla = cobyla_run(hgle_sampler_cobyla, x0, n_evals_budget)

        hgle_sampler_spsa = HGLESampler(sampler, ansatz, cost_op, config=HGLEConfig(track_diagnostics=False))
        _, f_spsa, nfev_spsa = spsa_diminishing(hgle_sampler_spsa, x0, n_evals_budget, seed=trial)

        results["CRVG"].append((f_crvg, nfev_crvg))
        results["COBYLA"].append((f_cobyla, nfev_cobyla))
        results["SPSA"].append((f_spsa, nfev_spsa))

        print(
            f"trial {trial}: CRVG={f_crvg:.4f} (nfev={nfev_crvg}) | "
            f"COBYLA={f_cobyla:.4f} (nfev={nfev_cobyla}) | "
            f"SPSA={f_spsa:.4f} (nfev={nfev_spsa})"
        )

    print(f"\nTrue ground-state energy: {ground_energy:.4f}\n")
    print(f"{'Optimizer':<10} {'Mean E':>10} {'Std E':>10} {'Best E':>10} {'Mean nfev':>10}")
    for name, vals in results.items():
        energies = np.array([v[0] for v in vals])
        nfevs = np.array([v[1] for v in vals])
        print(
            f"{name:<10} {energies.mean():>10.4f} {energies.std():>10.4f} "
            f"{energies.min():>10.4f} {nfevs.mean():>10.1f}"
        )


if __name__ == "__main__":
    main()
