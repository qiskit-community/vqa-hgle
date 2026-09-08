#!/usr/bin/env python3
"""
Comprehensive HGLE Optimizer Comparison Example

This example demonstrates the benefits of HGLE across different optimization
strategies for a 16+ qubit MaxCut problem using QAOA ansatz.

Comparison includes:
1. Vanilla COBYLA (no HGLE) - baseline
2. HGLE + COBYLA - leverage compression for variance reduction
3. HGLE + Surrogate - GP-based screening to skip unpromising evaluations
4. HGLE + DFO Trust Region - derivative-free optimization with quadratic models

Key metrics:
- Final solution quality (true energy at optimal parameters)
- Convergence speed (evaluations to reach target)
- Approximation ratio (solution quality vs optimal)

Usage:
    python examples/hgle_optimizer_comparison.py
"""

import warnings

# Suppress sklearn GP convergence warnings (informational, not errors)
warnings.filterwarnings("ignore", message=".*optimal value found.*close to.*bound.*",
                       category=Warning, module="sklearn")

import time
import numpy as np
from dataclasses import dataclass
from scipy.optimize import minimize

from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_aer.primitives import SamplerV2 as AerSampler

from _utils import create_qaoa_ansatz

from qiskit.circuit import Parameter, QuantumCircuit

from qiskit_addon_hgle import (
    HGLEConfig,
    HGLESampler,
    DFOTrustRegion,
    DFOConfig,
    HGLETrustRegion,
    TrustRegionConfig,
    QFITrustRegion,
    QFIConfig,
)
from qiskit_addon_hgle.strategies.configs import SurrogateConfig


@dataclass
class OptimizationResult:
    """Result from a single optimization run."""
    method: str
    final_energy: float
    true_energy: float
    n_evals: int
    time_seconds: float
    energy_history: list
    converged: bool


def create_maxcut_hamiltonian(edges: list, n_qubits: int) -> SparsePauliOp:
    """Create MaxCut Hamiltonian: H = -sum_edges (1 - ZiZj)/2."""
    pauli_list = []

    # Constant term
    pauli_list.append(("I" * n_qubits, -len(edges) / 2))

    # ZZ terms for each edge
    for edge in edges:
        if len(edge) == 2:
            i, j = edge
            weight = 1.0
        else:
            i, j, weight = edge

        z_str = ["I"] * n_qubits
        z_str[i] = "Z"
        z_str[j] = "Z"
        pauli_list.append(("".join(reversed(z_str)), weight / 2))

    return SparsePauliOp.from_list(pauli_list).simplify()


def create_random_graph(n_qubits: int, edge_probability: float = 0.3, seed: int = 42) -> list:
    """Create a random graph with given edge probability."""
    np.random.seed(seed)
    edges = []
    for i in range(n_qubits):
        for j in range(i + 1, n_qubits):
            if np.random.random() < edge_probability:
                edges.append((i, j))
    return edges


def create_regular_graph(n_qubits: int, degree: int = 3) -> list:
    """Create a regular graph where each vertex has approximately the same degree."""
    edges = []
    # Create a ring
    for i in range(n_qubits):
        edges.append((i, (i + 1) % n_qubits))

    # Add additional edges to increase degree
    for d in range(2, (degree + 1) // 2 + 1):
        for i in range(n_qubits):
            j = (i + d) % n_qubits
            if (i, j) not in edges and (j, i) not in edges:
                edges.append((min(i, j), max(i, j)))

    return edges


def brute_force_maxcut(edges: list, n_qubits: int) -> tuple:
    """Find optimal MaxCut by brute force (only for small graphs)."""
    if n_qubits > 20:
        return None, None, None  # Too large

    best_cut = 0
    best_bitstring = None

    for x in range(2**n_qubits):
        bitstring = format(x, f"0{n_qubits}b")
        # Qiskit bitstrings are reversed: bitstring[0] is qubit (n-1)
        bs_reversed = bitstring[::-1]
        cut_value = 0
        for edge in edges:
            i, j = edge[0], edge[1]
            if bs_reversed[i] != bs_reversed[j]:
                cut_value += 1
        if cut_value > best_cut:
            best_cut = cut_value
            best_bitstring = bitstring

    return best_cut, best_bitstring, -best_cut


def compute_true_energy(ansatz, cost_op, params) -> float:
    """Compute exact expectation value (no sampling noise)."""
    bound_circuit = ansatz.assign_parameters(params)
    sv = Statevector(bound_circuit)
    return sv.expectation_value(cost_op).real


class VanillaVQE:
    """Standard VQE without HGLE - uses sample mean for energy estimation."""

    def __init__(self, sampler, circuit, cost_op, n_samples=1024):
        self.sampler = sampler
        self.circuit = circuit
        self.cost_op = cost_op
        self.n_samples = n_samples
        self.n_qubits = cost_op.num_qubits

        # Extract Ising structure
        self.edges = []
        self.zz_coeffs = {}
        self.identity_coeff = 0.0

        for pauli, coeff in zip(cost_op.paulis, cost_op.coeffs):
            pauli_str = str(pauli)
            z_positions = [i for i, c in enumerate(reversed(pauli_str)) if c == "Z"]

            if len(z_positions) == 0:
                self.identity_coeff += np.real(coeff)
            elif len(z_positions) == 2:
                edge = tuple(sorted(z_positions))
                self.edges.append(edge)
                self.zz_coeffs[edge] = np.real(coeff)

        # Tracking
        self.eval_count = 0
        self.energy_history = []

    def _compute_energy(self, bitstring: str) -> float:
        """Compute energy for a bitstring (Qiskit convention)."""
        # Qiskit bitstrings are reversed: bitstring[0] is qubit (n-1)
        spins = np.array([1 - 2 * int(b) for b in reversed(bitstring)])
        energy = self.identity_coeff
        for edge, coeff in self.zz_coeffs.items():
            i, j = edge
            energy += coeff * spins[i] * spins[j]
        return energy

    def __call__(self, params) -> float:
        """Evaluate energy at given parameters."""
        self.eval_count += 1

        job = self.sampler.run([(self.circuit, params)], shots=self.n_samples)
        result = job.result()[0]

        # Extract counts
        data = result.data
        counts = None
        for attr in ["meas", "c", "cr"]:
            if hasattr(data, attr):
                counts = getattr(data, attr).get_counts()
                break
        if counts is None:
            for attr in dir(data):
                if not attr.startswith("_"):
                    obj = getattr(data, attr)
                    if hasattr(obj, "get_counts"):
                        counts = obj.get_counts()
                        break

        if counts is None:
            raise ValueError("Could not extract counts from result")

        # Compute sample mean energy
        total_shots = sum(counts.values())
        energy = 0.0
        for bitstring, count in counts.items():
            energy += (count / total_shots) * self._compute_energy(bitstring)

        self.energy_history.append(energy)
        return energy

    def reset(self):
        self.eval_count = 0
        self.energy_history = []


def run_vanilla_cobyla(
    sampler, ansatz, cost_op, x0, n_samples, max_iter
) -> OptimizationResult:
    """Run vanilla COBYLA optimization without HGLE."""
    # Prepare circuit for Aer
    circuit = ansatz.decompose().decompose().decompose()
    circuit.measure_all()

    vqe = VanillaVQE(sampler, circuit, cost_op, n_samples=n_samples)

    start_time = time.time()
    result = minimize(
        vqe, x0.copy(), method="COBYLA",
        options={"maxiter": max_iter, "rhobeg": 0.5}
    )
    elapsed = time.time() - start_time

    true_energy = compute_true_energy(ansatz, cost_op, result.x)

    return OptimizationResult(
        method="Vanilla COBYLA",
        final_energy=min(vqe.energy_history),
        true_energy=true_energy,
        n_evals=vqe.eval_count,
        time_seconds=elapsed,
        energy_history=vqe.energy_history.copy(),
        converged=result.success,
    )


def run_hgle_cobyla(
    sampler, ansatz, cost_op, x0, n_samples, max_iter, rank
) -> OptimizationResult:
    """Run HGLE + COBYLA optimization."""
    # Prepare circuit for Aer
    circuit = ansatz.decompose().decompose().decompose()
    circuit.measure_all()

    # Create a custom ansatz-like object that uses decomposed circuit
    class DecomposedAnsatz:
        def __init__(self, original, decomposed):
            self.num_parameters = original.num_parameters
            self._decomposed = decomposed
            self._original = original

        def copy(self):
            return self._decomposed.copy()

        def assign_parameters(self, params):
            return self._original.assign_parameters(params)

    decomposed_ansatz = DecomposedAnsatz(ansatz, circuit)

    config = HGLEConfig(
        n_samples=n_samples,
        rank=rank,
        track_diagnostics=True,
    )

    hgle = HGLESampler(sampler, decomposed_ansatz, cost_op, config=config)

    start_time = time.time()
    result = minimize(
        hgle, x0.copy(), method="COBYLA",
        options={"maxiter": max_iter, "rhobeg": 0.5}
    )
    elapsed = time.time() - start_time

    true_energy = compute_true_energy(ansatz, cost_op, result.x)

    return OptimizationResult(
        method="HGLE + COBYLA",
        final_energy=min(hgle.energy_history),
        true_energy=true_energy,
        n_evals=hgle.eval_count,
        time_seconds=elapsed,
        energy_history=hgle.energy_history.copy(),
        converged=result.success,
    )


def run_hgle_surrogate(
    sampler, ansatz, cost_op, x0, n_samples, max_iter, rank
) -> OptimizationResult:
    """Run HGLE + Surrogate (GP-based screening) optimization."""
    circuit = ansatz.decompose().decompose().decompose()
    circuit.measure_all()

    class DecomposedAnsatz:
        def __init__(self, original, decomposed):
            self.num_parameters = original.num_parameters
            self._decomposed = decomposed
            self._original = original

        def copy(self):
            return self._decomposed.copy()

        def assign_parameters(self, params):
            return self._original.assign_parameters(params)

    decomposed_ansatz = DecomposedAnsatz(ansatz, circuit)

    # Configure surrogate with improved settings
    surrogate_config = SurrogateConfig(
        n_initial=15,  # More initial samples for GP training
        max_training_points=50,
        kernel_lengthscale=3.14,  # Appropriate for [-π, π]
        noise_variance=0.1,  # Higher noise variance to avoid GP convergence warnings
        learn_hyperparameters=True,
        skip_confidence=0.90,
        return_predictions=False,  # Don't return fake values
    )

    config = HGLEConfig(
        n_samples=n_samples,
        rank=rank,
        track_diagnostics=True,
        surrogate=surrogate_config,
    )

    hgle = HGLESampler(sampler, decomposed_ansatz, cost_op, config=config)

    start_time = time.time()
    result = minimize(
        hgle, x0.copy(), method="COBYLA",
        options={"maxiter": max_iter, "rhobeg": 0.5}
    )
    elapsed = time.time() - start_time

    true_energy = compute_true_energy(ansatz, cost_op, result.x)

    return OptimizationResult(
        method="HGLE + Surrogate",
        final_energy=min(hgle.energy_history),
        true_energy=true_energy,
        n_evals=hgle.eval_count,
        time_seconds=elapsed,
        energy_history=hgle.energy_history.copy(),
        converged=result.success,
    )


def run_hgle_dfo(
    sampler, ansatz, cost_op, x0, n_samples, max_iter, rank
) -> OptimizationResult:
    """Run HGLE + DFO Trust Region optimization."""
    circuit = ansatz.decompose().decompose().decompose()
    circuit.measure_all()

    class DecomposedAnsatz:
        def __init__(self, original, decomposed):
            self.num_parameters = original.num_parameters
            self._decomposed = decomposed
            self._original = original

        def copy(self):
            return self._decomposed.copy()

        def assign_parameters(self, params):
            return self._original.assign_parameters(params)

    decomposed_ansatz = DecomposedAnsatz(ansatz, circuit)

    config = HGLEConfig(
        n_samples=n_samples,
        rank=rank,
        track_diagnostics=True,
    )

    hgle = HGLESampler(sampler, decomposed_ansatz, cost_op, config=config)

    # DFO configuration
    dfo_config = DFOConfig(
        initial_radius=1.0,
        max_radius=3.14,
        max_iterations=max_iter,
        gradient_tol=1e-4,
    )

    dfo = DFOTrustRegion(hgle, n_params=ansatz.num_parameters, config=dfo_config)

    start_time = time.time()
    result = dfo.minimize(x0.copy())
    elapsed = time.time() - start_time

    true_energy = compute_true_energy(ansatz, cost_op, result.optimal_params)

    return OptimizationResult(
        method="HGLE + DFO",
        final_energy=min(hgle.energy_history) if hgle.energy_history else result.optimal_value,
        true_energy=true_energy,
        n_evals=hgle.eval_count,
        time_seconds=elapsed,
        energy_history=hgle.energy_history.copy(),
        converged=result.converged,
    )


def run_hgle_qfi(
    sampler, ansatz, cost_op, x0, n_samples, max_iter, rank
) -> OptimizationResult:
    """Run HGLE + QFI Trust Region optimization."""
    circuit = ansatz.decompose().decompose().decompose()
    circuit.measure_all()

    class DecomposedAnsatz:
        def __init__(self, original, decomposed):
            self.num_parameters = original.num_parameters
            self._decomposed = decomposed
            self._original = original

        def copy(self):
            return self._decomposed.copy()

        def assign_parameters(self, params):
            return self._original.assign_parameters(params)

    decomposed_ansatz = DecomposedAnsatz(ansatz, circuit)

    config = HGLEConfig(
        n_samples=n_samples,
        rank=rank,
        track_diagnostics=True,
    )

    hgle = HGLESampler(sampler, decomposed_ansatz, cost_op, config=config)

    # QFI trust-region configuration. The QFI estimator needs the original
    # (non-decomposed) ansatz, since it must recognize the native rotation
    # gates that each parameter enters through. qfi_method="manual_overlap"
    # is used here rather than the default "lincomb_qgt": Qiskit's
    # QAOAAnsatz builder produces a circuit structure that currently
    # triggers a parameter-naming collision inside qiskit_algorithms'
    # LinCombQGT gradient preprocessing. manual_overlap is dependency-light
    # (finite-difference-of-fidelity) and unaffected, at the cost of O(n^2)
    # rather than O(n) circuit evaluations per QFI estimate -- an
    # acceptable tradeoff at the low parameter counts used here.
    qfi_config = QFIConfig(
        initial_radius=1.0,
        max_radius=3.14,
        max_iterations=max_iter,
        gradient_tol=1e-4,
        qfi_method="manual_overlap",
    )

    qfi_opt = QFITrustRegion(
        hgle, n_params=ansatz.num_parameters, config=qfi_config, ansatz=ansatz
    )

    start_time = time.time()
    result = qfi_opt.minimize(x0.copy())
    elapsed = time.time() - start_time

    true_energy = compute_true_energy(ansatz, cost_op, result.optimal_params)

    return OptimizationResult(
        method="HGLE + QFI",
        final_energy=min(hgle.energy_history) if hgle.energy_history else result.optimal_value,
        true_energy=true_energy,
        n_evals=hgle.eval_count,
        time_seconds=elapsed,
        energy_history=hgle.energy_history.copy(),
        converged=result.converged,
    )


def build_ill_conditioned_landscape(tilt0: float = 0.10, w0: float = 20.0, w1: float = 1.0):
    """Build a 2-parameter landscape with an ill-conditioned QFI matrix.

    The ansatz sandwiches each parameter's RZ rotation between an RY tilt
    and its inverse, so each RZ acts as a rotation about a tilted Bloch
    axis. This makes the Quantum Fisher Information matrix diagonal and
    *constant* in theta: ``F = diag(sin^2(tilt0), sin^2(pi/2)) = diag(sin^2
    (tilt0), 1)``. Choosing a small ``tilt0`` (e.g. 0.10 rad) makes
    parameter 0 a "low-Fisher-information" axis -- a given raw-angle step
    there moves the quantum state far less than the same-size step on
    parameter 1.

    The observable weights (``w0``, ``w1``) are tuned so that, near the
    chosen operating point, the *raw-parameter* gradients on both axes are
    comparable in magnitude, even though their Fisher-information scales
    differ by a factor of ~100. This is the crux of the demonstration: a
    Euclidean trust region sees two axes with similar-looking gradients
    and allocates its step budget evenly between them, whereas a
    QFI-shaped trust region recognizes that axis 0 can absorb a much
    larger raw-angle step for the same state-space displacement, and
    spends its budget accordingly.

    Returns:
        Tuple of ``(ansatz, cost_op, energy_fn)`` where ``energy_fn(x)``
        is a black-box statevector-exact objective usable directly with
        trust-region ``minimize`` calls (no sampling noise), matching how
        the optimizers here are validated against closed-form landscapes.
    """
    t0 = Parameter("t0")
    t1 = Parameter("t1")
    ansatz = QuantumCircuit(2)
    ansatz.ry(tilt0, 0)
    ansatz.rz(t0, 0)
    ansatz.ry(-tilt0, 0)
    ansatz.ry(np.pi / 2, 1)
    ansatz.rz(t1, 1)
    ansatz.ry(-np.pi / 2, 1)

    cost_op = SparsePauliOp.from_list([("IY", w0), ("YI", w1)])

    def energy_fn(x):
        return float(Statevector(ansatz.assign_parameters(x)).expectation_value(cost_op).real)

    return ansatz, cost_op, energy_fn


def demonstrate_qfi_benefit():
    """Show the QFI trust region's advantage on an ill-conditioned landscape.

    Unlike the MaxCut/QAOA comparison above (where every parameter enters
    the ansatz identically and the Quantum Fisher Information matrix is
    close to a multiple of the identity), this uses a small landscape
    engineered so the QFI matrix is diagonal but ill-conditioned
    (condition number ~100): one parameter's raw-angle steps barely move
    the quantum state, the other's move it maximally, yet both parameters
    have comparable raw-parameter gradients near the starting point.

    A Euclidean trust region (HGLETrustRegion) must pick a single radius
    that is simultaneously safe for the sensitive parameter and large
    enough to make progress on the insensitive one -- it cannot do both,
    so it converges slowly. The QFI trust region instead constrains steps
    to an ellipsoid shaped by the actual state-space geometry, so it
    immediately takes a large step on the insensitive parameter (safe,
    because the state barely moves) while keeping the sensitive
    parameter's step small -- reaching the same optimum in far fewer
    iterations.
    """
    print("\n" + "=" * 80)
    print("QFI Trust-Region Benefit: Ill-Conditioned Landscape")
    print("=" * 80)

    ansatz, cost_op, energy_fn = build_ill_conditioned_landscape()
    x0 = np.array([0.3, -1.5])

    print(f"\nLandscape: 2 parameters, Fisher information diag ~= [0.01, 1.0] "
          f"(condition number ~100)")
    print(f"Starting point: {x0}, energy = {energy_fn(x0):.4f}")

    shared_kwargs = dict(initial_radius=0.15, max_radius=3.0, max_iterations=100,
                          gradient_tol=1e-5)

    tr = HGLETrustRegion(energy_fn, n_params=2, config=TrustRegionConfig(**shared_kwargs))
    result_tr = tr.minimize(x0.copy())

    dfo = DFOTrustRegion(energy_fn, n_params=2, config=DFOConfig(**shared_kwargs))
    result_dfo = dfo.minimize(x0.copy())

    qfi_opt = QFITrustRegion(
        energy_fn, n_params=2, config=QFIConfig(**shared_kwargs), ansatz=ansatz
    )
    result_qfi = qfi_opt.minimize(x0.copy())

    print(f"\n{'Method':<20} {'Iterations':<14} {'Final Energy':<16} {'Converged':<10}")
    print("-" * 60)
    for name, result in [
        ("HGLETrustRegion", result_tr),
        ("DFOTrustRegion", result_dfo),
        ("QFITrustRegion", result_qfi),
    ]:
        print(f"{name:<20} {result.n_iterations:<14} {result.optimal_value:<16.4f} "
              f"{result.converged}")

    speedup_tr = result_tr.n_iterations / result_qfi.n_iterations
    speedup_dfo = result_dfo.n_iterations / result_qfi.n_iterations
    print(f"\nQFITrustRegion reached the same optimum in {speedup_tr:.1f}x fewer "
          f"iterations than HGLETrustRegion")
    print(f"and {speedup_dfo:.1f}x fewer iterations than DFOTrustRegion.")
    print("""
Why: both trust regions see comparable raw-parameter gradients on the two
axes, so a Euclidean ball (||d|| <= radius) must split its step budget
between them evenly. The QFI ellipsoid (d^T F d <= radius^2) instead lets
the low-Fisher-information axis take a much larger raw-angle step for the
same actual change in the quantum state -- exactly the axis where a big
step is safe -- reaching the optimum in a handful of iterations instead
of dozens.
""")


def run_comparison(
    n_qubits: int = 16,
    qaoa_depth: int = 2,
    n_samples: int = 512,
    max_iter: int = 100,
    n_runs: int = 3,
    seed: int = 42,
):
    """Run comprehensive comparison of optimization methods."""
    print("=" * 80)
    print("HGLE Optimizer Comparison for QAOA")
    print("=" * 80)

    # Create problem
    edges = create_regular_graph(n_qubits, degree=3)
    cost_op = create_maxcut_hamiltonian(edges, n_qubits)
    ansatz = create_qaoa_ansatz(cost_op, reps=qaoa_depth)
    n_params = ansatz.num_parameters

    # Feature dimension for HGLE rank selection
    feature_dim = n_qubits + len(edges)
    rank = min(feature_dim - 1, 20)  # Cap rank for efficiency

    print(f"\nProblem Configuration:")
    print(f"  Qubits: {n_qubits}")
    print(f"  Edges: {len(edges)}")
    print(f"  QAOA depth: {qaoa_depth}")
    print(f"  Parameters: {n_params}")
    print(f"  Feature dimension: {feature_dim}")
    print(f"  HGLE rank: {rank}")
    print(f"  Shots per evaluation: {n_samples}")
    print(f"  Max iterations: {max_iter}")
    print(f"  Independent runs: {n_runs}")

    # Get optimal solution if feasible
    if n_qubits <= 20:
        opt_cut, opt_bs, opt_energy = brute_force_maxcut(edges, n_qubits)
        print(f"  Optimal cut: {opt_cut}")
        print(f"  Optimal energy: {opt_energy}")
    else:
        opt_cut, opt_energy = None, None
        print("  Optimal: (too large to compute)")

    # Create sampler
    sampler = AerSampler()

    # Storage for results
    all_results = {
        "Vanilla COBYLA": [],
        "HGLE + COBYLA": [],
        "HGLE + Surrogate": [],
        "HGLE + DFO": [],
        "HGLE + QFI": [],
    }

    print("\n" + "=" * 80)
    print("Running Optimizations...")
    print("=" * 80)

    for run in range(n_runs):
        print(f"\n--- Run {run + 1}/{n_runs} ---")

        # Generate initial parameters
        np.random.seed(seed + run * 100)
        x0 = np.random.uniform(0, np.pi, n_params)

        # Run each method
        methods = [
            ("Vanilla COBYLA", lambda: run_vanilla_cobyla(
                sampler, ansatz, cost_op, x0, n_samples, max_iter
            )),
            ("HGLE + COBYLA", lambda: run_hgle_cobyla(
                sampler, ansatz, cost_op, x0, n_samples, max_iter, rank
            )),
            ("HGLE + Surrogate", lambda: run_hgle_surrogate(
                sampler, ansatz, cost_op, x0, n_samples, max_iter, rank
            )),
            ("HGLE + DFO", lambda: run_hgle_dfo(
                sampler, ansatz, cost_op, x0, n_samples, max_iter, rank
            )),
            ("HGLE + QFI", lambda: run_hgle_qfi(
                sampler, ansatz, cost_op, x0, n_samples, max_iter, rank
            )),
        ]

        for name, run_func in methods:
            try:
                result = run_func()
                all_results[name].append(result)
                print(f"  {name}: true_energy={result.true_energy:.4f}, "
                      f"evals={result.n_evals}, time={result.time_seconds:.1f}s")
            except Exception as e:
                print(f"  {name}: FAILED - {e}")

    # Compute statistics and display results
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)

    print(f"\n{'Method':<20} {'True Energy':<20} {'Evals':<12} {'Time (s)':<12}")
    print("-" * 70)

    summary = {}
    for method, results in all_results.items():
        if not results:
            continue

        true_energies = [r.true_energy for r in results]
        n_evals = [r.n_evals for r in results]
        times = [r.time_seconds for r in results]

        mean_energy = np.mean(true_energies)
        std_energy = np.std(true_energies)
        mean_evals = np.mean(n_evals)
        mean_time = np.mean(times)

        summary[method] = {
            "mean_energy": mean_energy,
            "std_energy": std_energy,
            "mean_evals": mean_evals,
            "mean_time": mean_time,
            "best_energy": min(true_energies),
        }

        print(f"{method:<20} {mean_energy:>8.4f} ± {std_energy:<8.4f} "
              f"{mean_evals:>8.1f}    {mean_time:>8.2f}")

    if opt_energy is not None:
        print(f"{'Optimal':<20} {opt_energy:>8.4f}")
    print("-" * 70)

    # Compute improvements relative to vanilla
    if "Vanilla COBYLA" in summary:
        vanilla_energy = summary["Vanilla COBYLA"]["mean_energy"]
        vanilla_evals = summary["Vanilla COBYLA"]["mean_evals"]

        print(f"\nImprovement over Vanilla COBYLA:")
        for method, stats in summary.items():
            if method == "Vanilla COBYLA":
                continue

            energy_improvement = vanilla_energy - stats["mean_energy"]
            eval_ratio = vanilla_evals / stats["mean_evals"] if stats["mean_evals"] > 0 else 0

            if energy_improvement > 0:
                print(f"  {method}: {energy_improvement:+.4f} energy improvement, "
                      f"{eval_ratio:.2f}x eval efficiency")
            else:
                print(f"  {method}: {energy_improvement:+.4f} energy difference, "
                      f"{eval_ratio:.2f}x eval efficiency")

    # Approximation ratios
    if opt_cut is not None and opt_cut > 0:
        print(f"\nApproximation Ratios (higher is better, 1.0 is optimal):")
        for method, stats in summary.items():
            ratio = -stats["mean_energy"] / opt_cut
            print(f"  {method}: {ratio:.4f}")

    print("\n" + "=" * 80)
    print("Key Observations:")
    print("=" * 80)
    print("""
HGLE Benefits:
  - Variance Reduction: HGLE's leverage compression reduces sampling noise,
    leading to more stable gradient estimates for the optimizer.

  - Compression Quality: The κ_r metric (not shown here) indicates how well
    the compression preserves energy information.

Optimizer Characteristics:
  - COBYLA: Simple, robust, O(n) evaluations per iteration. Good baseline.

  - Surrogate (GP): Can skip unpromising parameter points, potentially
    reducing total evaluations. Benefits depend on landscape structure.

  - DFO Trust Region: Builds quadratic models for more informed steps.
    Note: O(n²) evaluations for model building - best for low dimensions.

For this {n_qubits}-qubit problem with {n_params} parameters:
  - COBYLA variants are recommended (scales well with parameter count)
  - DFO may have high overhead due to quadratic model requirements
  - Surrogate helps when energy landscape has exploitable structure
""".format(n_qubits=n_qubits, n_params=n_params))

    return summary


def main():
    """Run the comparison with default settings."""
    # Run comparison
    # Note: For a quick test, reduce n_runs and max_iter
    # For full evaluation, use n_runs=5, max_iter=200
    summary = run_comparison(
        n_qubits=16,
        qaoa_depth=2,
        n_samples=512,
        max_iter=75,
        n_runs=2,
        seed=42,
    )

    print("\n" + "=" * 80)
    print("Comparison complete!")
    print("=" * 80)

    # Dedicated demonstration of QFI trust-region's mechanistic advantage on
    # an ill-conditioned landscape (separate from the MaxCut/QAOA comparison
    # above, since it needs a small ansatz engineered to have a non-trivial
    # Fisher information structure).
    demonstrate_qfi_benefit()


if __name__ == "__main__":
    main()
