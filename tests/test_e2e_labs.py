# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""End-to-end tests for LABS optimization with and without HGLE.

These tests compare:
1. HGLE-optimized LABS (using HGLESampler with compression)
2. Direct VQE for LABS (using Estimator without compression)

This validates that HGLE provides meaningful optimization for the
LABS problem while potentially offering computational benefits.
"""

import numpy as np
import pytest
from qiskit.circuit.library import efficient_su2, real_amplitudes
from qiskit.primitives import StatevectorEstimator, StatevectorSampler
from scipy.optimize import minimize

from vqa_hgle import AdaptiveHGLE, HGLEConfig, HGLESampler
from vqa_hgle.utils import (
    brute_force_labs,
    labs_energy,
    labs_hamiltonian,
    labs_merit_factor,
)


def get_best_bitstring_from_circuit(ansatz, params, n_qubits):
    """Get the most probable bitstring from an optimized circuit."""
    from qiskit.quantum_info import Statevector

    bound_circuit = ansatz.assign_parameters(params)
    sv = Statevector(bound_circuit)
    probs = sv.probabilities_dict()
    best_bitstring = max(probs, key=probs.get)
    return best_bitstring, probs[best_bitstring]


def evaluate_labs_solution(bitstring, n):
    """Evaluate a bitstring as a LABS solution."""
    # Convert using Qiskit convention: qubit i has bit value bitstring[n-1-i]
    seq = [1 - 2 * int(bitstring[n - 1 - i]) for i in range(n)]
    energy = labs_energy(seq)
    merit = labs_merit_factor(seq)
    return energy, merit, seq


class TestLABSDirectVQE:
    """Test direct VQE optimization for LABS (without HGLE)."""

    def test_direct_vqe_labs_small(self):
        """Test direct VQE optimization for small LABS instance."""
        n = 5
        H = labs_hamiltonian(n)

        # Get optimal for comparison
        opt_energy, _opt_bitstring, opt_merit = brute_force_labs(n)

        ansatz = efficient_su2(n, reps=2)
        estimator = StatevectorEstimator()

        # Direct VQE objective function
        eval_count = 0
        energy_history = []

        def vqe_objective(params):
            nonlocal eval_count
            eval_count += 1
            job = estimator.run([(ansatz, H, params)])
            energy = job.result()[0].data.evs
            energy_history.append(float(energy))
            return float(energy)

        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

        result = minimize(vqe_objective, x0, method="COBYLA", options={"maxiter": 150})

        # Get solution
        best_bs, prob = get_best_bitstring_from_circuit(ansatz, result.x, n)
        found_energy, found_merit, _ = evaluate_labs_solution(best_bs, n)

        print(f"\n=== Direct VQE LABS (n={n}) ===")
        print(f"Optimal: energy={opt_energy}, merit={opt_merit:.2f}")
        print(f"Found: energy={found_energy}, merit={found_merit:.2f}")
        print(f"VQE energy: {result.fun:.2f}")
        print(f"Best bitstring: {best_bs} (prob={prob:.3f})")
        print(f"Evaluations: {eval_count}")

        # Should improve from random
        assert result.fun < energy_history[0], "VQE should improve energy"

    def test_direct_vqe_labs_medium(self):
        """Test direct VQE on medium LABS instance."""
        n = 7
        H = labs_hamiltonian(n)

        opt_energy, _opt_bitstring, opt_merit = brute_force_labs(n)

        ansatz = efficient_su2(n, reps=2)
        estimator = StatevectorEstimator()

        eval_count = 0
        energy_history = []

        def vqe_objective(params):
            nonlocal eval_count
            eval_count += 1
            job = estimator.run([(ansatz, H, params)])
            energy = job.result()[0].data.evs
            energy_history.append(float(energy))
            return float(energy)

        np.random.seed(123)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

        result = minimize(vqe_objective, x0, method="COBYLA", options={"maxiter": 200})

        best_bs, _prob = get_best_bitstring_from_circuit(ansatz, result.x, n)
        found_energy, found_merit, _ = evaluate_labs_solution(best_bs, n)

        print(f"\n=== Direct VQE LABS (n={n}) ===")
        print(f"Optimal: energy={opt_energy}, merit={opt_merit:.2f}")
        print(f"Found: energy={found_energy}, merit={found_merit:.2f}")
        print(f"VQE energy: {result.fun:.2f}")
        print(f"Evaluations: {eval_count}")

        assert result.fun < energy_history[0], "VQE should improve energy"


class TestLABSWithHGLE:
    """Test HGLE optimization for LABS."""

    def test_hgle_labs_small(self):
        """Test HGLE optimization for small LABS instance."""
        n = 5
        H = labs_hamiltonian(n)

        opt_energy, _opt_bitstring, opt_merit = brute_force_labs(n)

        ansatz = efficient_su2(n, reps=2)
        sampler = StatevectorSampler()

        hgle = HGLESampler(
            sampler,
            ansatz,
            H,
            config=HGLEConfig(n_samples=512, rank=8, track_diagnostics=True),
        )

        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

        result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 150})

        best_bs, prob = get_best_bitstring_from_circuit(ansatz, result.x, n)
        found_energy, found_merit, _ = evaluate_labs_solution(best_bs, n)

        print(f"\n=== HGLE LABS (n={n}) ===")
        print(f"Optimal: energy={opt_energy}, merit={opt_merit:.2f}")
        print(f"Found: energy={found_energy}, merit={found_merit:.2f}")
        print(f"HGLE energy: {result.fun:.2f}")
        print(f"Best bitstring: {best_bs} (prob={prob:.3f})")
        print(f"Evaluations: {hgle.eval_count}")
        print(f"Mean kappa_r: {np.mean(hgle.kappa_history):.3f}")
        if hgle.hes_history:
            print(f"Mean HES: {np.mean(hgle.hes_history):.3f}")

        # Verify optimization improved
        assert result.fun < hgle.energy_history[0], "HGLE should improve energy"

        # Verify compression is happening
        assert np.mean(hgle.kappa_history) < 0.9, "Should have meaningful compression"

    def test_hgle_labs_medium(self):
        """Test HGLE on medium LABS instance."""
        n = 7
        H = labs_hamiltonian(n)

        opt_energy, _opt_bitstring, opt_merit = brute_force_labs(n)

        ansatz = efficient_su2(n, reps=2)
        sampler = StatevectorSampler()

        hgle = HGLESampler(
            sampler,
            ansatz,
            H,
            config=HGLEConfig(n_samples=1024, rank=12, track_diagnostics=True),
        )

        np.random.seed(123)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

        result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 200})

        best_bs, _prob = get_best_bitstring_from_circuit(ansatz, result.x, n)
        found_energy, found_merit, _ = evaluate_labs_solution(best_bs, n)

        print(f"\n=== HGLE LABS (n={n}) ===")
        print(f"Optimal: energy={opt_energy}, merit={opt_merit:.2f}")
        print(f"Found: energy={found_energy}, merit={found_merit:.2f}")
        print(f"HGLE energy: {result.fun:.2f}")
        print(f"Evaluations: {hgle.eval_count}")
        print(f"Mean kappa_r: {np.mean(hgle.kappa_history):.3f}")

        assert result.fun < hgle.energy_history[0], "HGLE should improve energy"


class TestLABSComparison:
    """Compare HGLE vs Direct VQE for LABS."""

    def test_compare_hgle_vs_direct_small(self):
        """Compare HGLE and direct VQE on the same LABS instance."""
        n = 5
        H = labs_hamiltonian(n)

        opt_energy, _opt_bitstring, opt_merit = brute_force_labs(n)

        ansatz = efficient_su2(n, reps=2)
        sampler = StatevectorSampler()
        estimator = StatevectorEstimator()

        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)
        maxiter = 100

        # HGLE optimization
        hgle = HGLESampler(
            sampler,
            ansatz,
            H,
            config=HGLEConfig(n_samples=512, rank=8),
        )
        result_hgle = minimize(hgle, x0.copy(), method="COBYLA", options={"maxiter": maxiter})

        # Direct VQE optimization
        vqe_evals = 0
        vqe_history = []

        def vqe_objective(params):
            nonlocal vqe_evals
            vqe_evals += 1
            job = estimator.run([(ansatz, H, params)])
            energy = job.result()[0].data.evs
            vqe_history.append(float(energy))
            return float(energy)

        result_vqe = minimize(
            vqe_objective, x0.copy(), method="COBYLA", options={"maxiter": maxiter}
        )

        # Get solutions
        hgle_bs, _hgle_prob = get_best_bitstring_from_circuit(ansatz, result_hgle.x, n)
        vqe_bs, _vqe_prob = get_best_bitstring_from_circuit(ansatz, result_vqe.x, n)

        hgle_labs_energy, hgle_merit, _ = evaluate_labs_solution(hgle_bs, n)
        vqe_labs_energy, vqe_merit, _ = evaluate_labs_solution(vqe_bs, n)

        print(f"\n=== HGLE vs Direct VQE Comparison (LABS n={n}) ===")
        print(f"Optimal: energy={opt_energy}, merit={opt_merit:.2f}")
        print("\nHGLE:")
        print(f"  Optimizer energy: {result_hgle.fun:.2f}")
        print(f"  LABS energy: {hgle_labs_energy}")
        print(f"  Merit factor: {hgle_merit:.2f}")
        print(f"  Evaluations: {hgle.eval_count}")
        print(f"  Mean kappa_r: {np.mean(hgle.kappa_history):.3f}")
        print("\nDirect VQE:")
        print(f"  Optimizer energy: {result_vqe.fun:.2f}")
        print(f"  LABS energy: {vqe_labs_energy}")
        print(f"  Merit factor: {vqe_merit:.2f}")
        print(f"  Evaluations: {vqe_evals}")

        # Both should improve from initial
        assert result_hgle.fun < hgle.energy_history[0], "HGLE should improve"
        assert result_vqe.fun < vqe_history[0], "VQE should improve"

    def test_compare_hgle_vs_direct_medium(self):
        """Compare HGLE and direct VQE on medium LABS instance."""
        n = 6
        H = labs_hamiltonian(n)

        opt_energy, _opt_bitstring, opt_merit = brute_force_labs(n)

        ansatz = real_amplitudes(n, reps=2, entanglement="linear")
        sampler = StatevectorSampler()
        estimator = StatevectorEstimator()

        np.random.seed(456)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)
        maxiter = 120

        # HGLE
        hgle = HGLESampler(
            sampler,
            ansatz,
            H,
            config=HGLEConfig(n_samples=512, rank=10),
        )
        result_hgle = minimize(hgle, x0.copy(), method="COBYLA", options={"maxiter": maxiter})

        # Direct VQE
        vqe_evals = 0

        def vqe_objective(params):
            nonlocal vqe_evals
            vqe_evals += 1
            job = estimator.run([(ansatz, H, params)])
            return float(job.result()[0].data.evs)

        result_vqe = minimize(
            vqe_objective, x0.copy(), method="COBYLA", options={"maxiter": maxiter}
        )

        hgle_bs, _ = get_best_bitstring_from_circuit(ansatz, result_hgle.x, n)
        vqe_bs, _ = get_best_bitstring_from_circuit(ansatz, result_vqe.x, n)

        hgle_labs_energy, hgle_merit, _ = evaluate_labs_solution(hgle_bs, n)
        vqe_labs_energy, vqe_merit, _ = evaluate_labs_solution(vqe_bs, n)

        print(f"\n=== HGLE vs Direct VQE (LABS n={n}) ===")
        print(f"Optimal: energy={opt_energy}, merit={opt_merit:.2f}")
        print(
            f"\nHGLE: LABS_energy={hgle_labs_energy}, merit={hgle_merit:.2f}, evals={hgle.eval_count}"
        )
        print(f"VQE:  LABS_energy={vqe_labs_energy}, merit={vqe_merit:.2f}, evals={vqe_evals}")

        # Verify both methods work
        assert np.isfinite(result_hgle.fun)
        assert np.isfinite(result_vqe.fun)


class TestAdaptiveHGLELABS:
    """Test AdaptiveHGLE with LABS problems."""

    def test_adaptive_hgle_labs(self):
        """Test AdaptiveHGLE auto-configuration for LABS."""
        n = 5
        H = labs_hamiltonian(n)

        opt_energy, _, opt_merit = brute_force_labs(n)

        ansatz = efficient_su2(n, reps=2)
        sampler = StatevectorSampler()

        adaptive = AdaptiveHGLE(sampler, ansatz, H)

        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

        result = minimize(adaptive, x0, method="COBYLA", options={"maxiter": 100})

        best_bs, _prob = get_best_bitstring_from_circuit(ansatz, result.x, n)
        found_energy, found_merit, _ = evaluate_labs_solution(best_bs, n)

        print(f"\n=== AdaptiveHGLE LABS (n={n}) ===")
        print(f"Optimal: energy={opt_energy}, merit={opt_merit:.2f}")
        print(f"Found: energy={found_energy}, merit={found_merit:.2f}")
        print(f"Selected regime: {adaptive.selected_regime}")
        if adaptive.pilot_diagnostics:
            print(f"Pilot HES: {adaptive.pilot_diagnostics.hes:.3f}")
        print(f"Evaluations: {adaptive.eval_count}")

        # Verify AdaptiveHGLE works with higher-order Hamiltonians
        assert adaptive.is_initialized
        assert adaptive.selected_regime is not None


class TestLABSSolutionQuality:
    """Test solution quality metrics for LABS."""

    def test_solution_approaches_optimal_small(self):
        """Test that optimization finds near-optimal solution for small n."""
        n = 5
        H = labs_hamiltonian(n)

        opt_energy, _opt_bitstring, _opt_merit = brute_force_labs(n)

        ansatz = efficient_su2(n, reps=3)  # More expressive ansatz
        sampler = StatevectorSampler()

        # Try multiple random starts - LABS is a hard optimization problem
        best_labs_energy = float("inf")

        for seed in [42, 123, 456, 789, 999]:
            hgle = HGLESampler(
                sampler,
                ansatz,
                H,
                config=HGLEConfig(n_samples=1024, rank=10),
            )

            np.random.seed(seed)
            x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

            result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 150})

            bs, _ = get_best_bitstring_from_circuit(ansatz, result.x, n)
            labs_energy_found, _, _ = evaluate_labs_solution(bs, n)

            if labs_energy_found < best_labs_energy:
                best_labs_energy = labs_energy_found

        approximation_ratio = opt_energy / best_labs_energy if best_labs_energy > 0 else 0

        print(f"\n=== LABS Solution Quality (n={n}) ===")
        print(f"Optimal energy: {opt_energy}")
        print(f"Best found energy: {best_labs_energy}")
        print(f"Approximation ratio: {approximation_ratio:.3f}")

        # Should find a reasonably good solution (within 5x optimal)
        # LABS is a challenging optimization problem
        assert best_labs_energy <= opt_energy * 5, (
            f"Should find solution within 5x optimal: found {best_labs_energy}, optimal {opt_energy}"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
