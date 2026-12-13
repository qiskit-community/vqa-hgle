# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for HGLE with different ansatz types.

HGLE is ansatz-agnostic and works with any parameterized quantum circuit,
not just QAOAAnsatz. This module tests compatibility with common VQE ansatzes:
- EfficientSU2
- TwoLocal
- RealAmplitudes

Note: The Hamiltonian must still be Ising (Z and ZZ terms only) for the
current implementation.
"""

import numpy as np

try:
    import pytest
except ImportError:
    pytest = None

from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import efficient_su2, n_local, real_amplitudes
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import SparsePauliOp
from scipy.optimize import minimize

from vqa_hgle import (
    HGLE,
    AdaptiveHGLE,
    HGLEConfig,
    HGLESampler,
)


def create_ising_hamiltonian(n_qubits: int, coupling: float = 0.5) -> SparsePauliOp:
    """Create a simple Ising Hamiltonian for testing.

    H = Σ J * Z_i Z_{i+1} + Σ h * Z_i
    """
    pauli_list = []

    # ZZ coupling terms (nearest neighbor)
    for i in range(n_qubits - 1):
        z_str = ["I"] * n_qubits
        z_str[i] = "Z"
        z_str[i + 1] = "Z"
        pauli_str = "".join(reversed(z_str))
        pauli_list.append((pauli_str, coupling))

    # Z local field terms
    for i in range(n_qubits):
        z_str = ["I"] * n_qubits
        z_str[i] = "Z"
        pauli_str = "".join(reversed(z_str))
        pauli_list.append((pauli_str, 0.1))

    return SparsePauliOp.from_list(pauli_list).simplify()


class TestEfficientSU2Ansatz:
    """Tests for HGLE with EfficientSU2 ansatz."""

    def test_hgle_sampler_with_efficientsu2(self):
        """Test HGLESampler works with EfficientSU2 ansatz."""
        n_qubits = 4
        cost_op = create_ising_hamiltonian(n_qubits)

        # EfficientSU2: hardware-efficient ansatz with RY and RZ rotations
        ansatz = efficient_su2(n_qubits, reps=2)

        sampler = StatevectorSampler()
        hgle = HGLESampler(
            sampler,
            ansatz,
            cost_op,
            config=HGLEConfig(n_samples=1024, rank=5),
        )

        # Random initial parameters
        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

        # Single evaluation
        result = hgle.evaluate(x0)

        assert result.energy is not None
        assert result.compression.kappa_r >= 0
        assert hgle.eval_count == 1

        print("\n=== EfficientSU2 Ansatz ===")
        print(f"Num parameters: {ansatz.num_parameters}")
        print(f"Energy: {result.energy:.4f}")
        print(f"κ_r: {result.compression.kappa_r:.4f}")

    def test_optimization_with_efficientsu2(self):
        """Test full optimization with EfficientSU2 ansatz."""
        n_qubits = 3
        cost_op = create_ising_hamiltonian(n_qubits)

        ansatz = efficient_su2(n_qubits, reps=1)
        sampler = StatevectorSampler()

        hgle = HGLESampler(
            sampler,
            ansatz,
            cost_op,
            config=HGLEConfig(n_samples=512, rank=4),
        )

        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

        result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 50})

        print("\n=== EfficientSU2 Optimization ===")
        print(f"Initial energy: {hgle(x0):.4f}")
        print(f"Final energy: {result.fun:.4f}")
        print(f"Evaluations: {hgle.eval_count}")

        # Energy should improve or stay same
        assert result.fun <= hgle._history[0].energy + 0.1


class TestTwoLocalAnsatz:
    """Tests for HGLE with TwoLocal ansatz."""

    def test_hgle_sampler_with_twolocal(self):
        """Test HGLESampler works with TwoLocal ansatz."""
        n_qubits = 4
        cost_op = create_ising_hamiltonian(n_qubits)

        # TwoLocal: customizable ansatz with rotation and entanglement layers
        ansatz = n_local(
            n_qubits,
            rotation_blocks=["ry", "rz"],
            entanglement_blocks="cx",
            entanglement="linear",
            reps=2,
        )

        sampler = StatevectorSampler()
        hgle = HGLESampler(
            sampler,
            ansatz,
            cost_op,
            config=HGLEConfig(n_samples=1024, rank=5),
        )

        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

        result = hgle.evaluate(x0)

        assert result.energy is not None
        assert result.compression.kappa_r >= 0

        print("\n=== TwoLocal Ansatz ===")
        print(f"Num parameters: {ansatz.num_parameters}")
        print(f"Energy: {result.energy:.4f}")
        print(f"κ_r: {result.compression.kappa_r:.4f}")

    def test_twolocal_with_different_entanglement(self):
        """Test TwoLocal with different entanglement patterns."""
        n_qubits = 4
        cost_op = create_ising_hamiltonian(n_qubits)
        sampler = StatevectorSampler()

        entanglement_types = ["linear", "circular", "full"]

        for ent_type in entanglement_types:
            ansatz = n_local(
                n_qubits,
                rotation_blocks="ry",
                entanglement_blocks="cz",
                entanglement=ent_type,
                reps=1,
            )

            hgle = HGLESampler(
                sampler,
                ansatz,
                cost_op,
                config=HGLEConfig(n_samples=512, rank=4),
            )

            np.random.seed(42)
            x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

            result = hgle.evaluate(x0)

            print(f"\n=== TwoLocal ({ent_type} entanglement) ===")
            print(f"Num parameters: {ansatz.num_parameters}")
            print(f"Energy: {result.energy:.4f}")

            assert result.energy is not None


class TestRealAmplitudesAnsatz:
    """Tests for HGLE with RealAmplitudes ansatz."""

    def test_hgle_sampler_with_realamplitudes(self):
        """Test HGLESampler works with RealAmplitudes ansatz."""
        n_qubits = 4
        cost_op = create_ising_hamiltonian(n_qubits)

        # RealAmplitudes: ansatz with only real amplitudes (RY rotations + CX)
        ansatz = real_amplitudes(n_qubits, reps=2)

        sampler = StatevectorSampler()
        hgle = HGLESampler(
            sampler,
            ansatz,
            cost_op,
            config=HGLEConfig(n_samples=1024, rank=5),
        )

        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

        result = hgle.evaluate(x0)

        assert result.energy is not None
        assert result.compression.kappa_r >= 0

        print("\n=== RealAmplitudes Ansatz ===")
        print(f"Num parameters: {ansatz.num_parameters}")
        print(f"Energy: {result.energy:.4f}")
        print(f"κ_r: {result.compression.kappa_r:.4f}")

    def test_optimization_with_realamplitudes(self):
        """Test optimization with RealAmplitudes ansatz."""
        n_qubits = 3
        cost_op = create_ising_hamiltonian(n_qubits)

        ansatz = real_amplitudes(n_qubits, reps=2)
        sampler = StatevectorSampler()

        hgle = HGLESampler(
            sampler,
            ansatz,
            cost_op,
            config=HGLEConfig(n_samples=512, rank=4),
        )

        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)
        initial_energy = hgle(x0)

        result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 50})

        print("\n=== RealAmplitudes Optimization ===")
        print(f"Initial energy: {initial_energy:.4f}")
        print(f"Final energy: {result.fun:.4f}")
        print(f"Evaluations: {hgle.eval_count}")


class TestAdaptiveHGLEWithDifferentAnsatz:
    """Tests for AdaptiveHGLE with different ansatz types."""

    def test_adaptive_with_efficientsu2(self):
        """Test AdaptiveHGLE works with EfficientSU2."""
        n_qubits = 4
        cost_op = create_ising_hamiltonian(n_qubits)

        ansatz = efficient_su2(n_qubits, reps=1)
        sampler = StatevectorSampler()

        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op)

        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

        result = minimize(adaptive, x0, method="COBYLA", options={"maxiter": 30})

        print("\n=== AdaptiveHGLE + EfficientSU2 ===")
        print(f"Selected regime: {adaptive.selected_regime}")
        if adaptive.pilot_diagnostics:
            print(f"Pilot HES: {adaptive.pilot_diagnostics.hes:.3f}")
        print(f"Final energy: {result.fun:.4f}")

        assert adaptive.selected_regime is not None

    def test_adaptive_with_twolocal(self):
        """Test AdaptiveHGLE works with TwoLocal."""
        n_qubits = 4
        cost_op = create_ising_hamiltonian(n_qubits)

        ansatz = n_local(n_qubits, "ry", "cz", reps=1)
        sampler = StatevectorSampler()

        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op)

        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

        result = minimize(adaptive, x0, method="COBYLA", options={"maxiter": 30})

        print("\n=== AdaptiveHGLE + TwoLocal ===")
        print(f"Selected regime: {adaptive.selected_regime}")
        print(f"Final energy: {result.fun:.4f}")


class TestHGLEClassWithDifferentAnsatz:
    """Tests for HGLE class with different ansatz types."""

    def test_hgle_class_with_efficientsu2(self):
        """Test HGLE class works with EfficientSU2."""
        n_qubits = 3
        cost_op = create_ising_hamiltonian(n_qubits)

        ansatz = efficient_su2(n_qubits, reps=1)
        sampler = StatevectorSampler()

        hgle = HGLE(sampler, ansatz, optimizer="cobyla")
        result = hgle.compute_minimum_eigenvalue(cost_op)

        print("\n=== HGLE Class + EfficientSU2 ===")
        print(f"Eigenvalue: {result.eigenvalue:.4f}")
        print(f"Evaluations: {result.optimizer_evals}")

        assert result.eigenvalue is not None
        assert result.optimal_point is not None
        assert len(result.optimal_point) == ansatz.num_parameters

    def test_hgle_class_with_realamplitudes(self):
        """Test HGLE class works with RealAmplitudes."""
        n_qubits = 3
        cost_op = create_ising_hamiltonian(n_qubits)

        ansatz = real_amplitudes(n_qubits, reps=1)
        sampler = StatevectorSampler()

        hgle = HGLE(sampler, ansatz, optimizer="cobyla")
        result = hgle.compute_minimum_eigenvalue(cost_op)

        print("\n=== HGLE Class + RealAmplitudes ===")
        print(f"Eigenvalue: {result.eigenvalue:.4f}")
        print(f"Evaluations: {result.optimizer_evals}")

        assert result.eigenvalue is not None


class TestCustomAnsatz:
    """Tests for HGLE with custom user-defined ansatz."""

    def test_hgle_with_custom_ansatz(self):
        """Test HGLE works with a custom user-defined circuit."""
        n_qubits = 3
        cost_op = create_ising_hamiltonian(n_qubits)

        # Build a simple custom ansatz
        from qiskit.circuit import Parameter

        ansatz = QuantumCircuit(n_qubits)
        params = [Parameter(f"θ_{i}") for i in range(2 * n_qubits)]

        # First layer: RY on all qubits
        for i in range(n_qubits):
            ansatz.ry(params[i], i)

        # Entanglement: CX ladder
        for i in range(n_qubits - 1):
            ansatz.cx(i, i + 1)

        # Second layer: RY on all qubits
        for i in range(n_qubits):
            ansatz.ry(params[n_qubits + i], i)

        sampler = StatevectorSampler()
        hgle = HGLESampler(
            sampler,
            ansatz,
            cost_op,
            config=HGLEConfig(n_samples=512, rank=4),
        )

        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, len(params))

        result = hgle.evaluate(x0)

        print("\n=== Custom Ansatz ===")
        print(f"Num parameters: {len(params)}")
        print(f"Energy: {result.energy:.4f}")
        print(f"κ_r: {result.compression.kappa_r:.4f}")

        assert result.energy is not None

    def test_hgle_with_initial_state(self):
        """Test HGLE with ansatz that includes initial state preparation."""
        n_qubits = 3
        cost_op = create_ising_hamiltonian(n_qubits)

        from qiskit.circuit import Parameter

        # Ansatz with initial |+⟩ state
        ansatz = QuantumCircuit(n_qubits)

        # Initial state: |+⟩^n
        ansatz.h(range(n_qubits))

        # Parameterized layer
        params = [Parameter(f"θ_{i}") for i in range(n_qubits)]
        for i in range(n_qubits):
            ansatz.rz(params[i], i)

        # Entanglement
        for i in range(n_qubits - 1):
            ansatz.cx(i, i + 1)

        sampler = StatevectorSampler()
        hgle = HGLESampler(
            sampler,
            ansatz,
            cost_op,
            config=HGLEConfig(n_samples=512),
        )

        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, len(params))

        result = hgle.evaluate(x0)

        print("\n=== Ansatz with Initial State ===")
        print(f"Energy: {result.energy:.4f}")

        assert result.energy is not None


def brute_force_maxcut(edges: list, n_qubits: int) -> tuple[int, str]:
    """Find optimal MaxCut solution by brute force."""
    best_cut = 0
    best_bitstring = None
    for x in range(2**n_qubits):
        bitstring = format(x, f"0{n_qubits}b")
        cut = sum(1 for i, j in edges if bitstring[i] != bitstring[j])
        if cut > best_cut:
            best_cut = cut
            best_bitstring = bitstring
    return best_cut, best_bitstring


def get_cut_value(bitstring: str, edges: list) -> int:
    """Compute cut value for a bitstring (Qiskit little-endian ordering)."""
    n = len(bitstring)
    return sum(1 for i, j in edges if bitstring[n - 1 - i] != bitstring[n - 1 - j])


class TestMaxCutWithVQEAnsatz:
    """Tests for solving MaxCut using VQE-style ansatzes instead of QAOAAnsatz."""

    def test_maxcut_with_efficientsu2(self):
        """Test MaxCut optimization using EfficientSU2 ansatz finds near-optimal solution."""
        from qiskit.quantum_info import Statevector

        from vqa_hgle.utils import maxcut_operator

        # Simple 4-node cycle graph (optimal cut = 4)
        edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
        n_qubits = 4

        optimal_cut, optimal_bs = brute_force_maxcut(edges, n_qubits)
        print("\n=== MaxCut with EfficientSU2 ===")
        print(f"Graph: {n_qubits} nodes, {len(edges)} edges")
        print(f"Optimal cut: {optimal_cut}, bitstring: {optimal_bs}")

        cost_op = maxcut_operator(edges, n_qubits=n_qubits)
        ansatz = efficient_su2(n_qubits, reps=2)
        sampler = StatevectorSampler(seed=42)

        # Use multiple random starts to handle optimization landscape variability
        best_cut = 0
        best_bitstring = None

        for seed in [42, 123, 456]:
            hgle = HGLESampler(
                sampler,
                ansatz,
                cost_op,
                config=HGLEConfig(n_samples=1024, rank=6),
            )

            np.random.seed(seed)
            x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

            result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 150})

            # Extract solution from optimized circuit
            opt_circuit = ansatz.assign_parameters(result.x)
            sv = Statevector(opt_circuit)
            probs = sv.probabilities_dict()
            bitstring = max(probs, key=probs.get)
            found_cut = get_cut_value(bitstring, edges)

            if found_cut > best_cut:
                best_cut = found_cut
                best_bitstring = bitstring

        approx_ratio = best_cut / optimal_cut

        print(f"Found cut: {best_cut}, bitstring: {best_bitstring}")
        print(f"Approximation ratio: {approx_ratio:.3f}")

        # Verify we find a good solution (at least 75% of optimal)
        assert approx_ratio >= 0.75, f"Approximation ratio {approx_ratio:.3f} < 0.75"

    def test_maxcut_with_realamplitudes(self):
        """Test MaxCut optimization using RealAmplitudes ansatz finds near-optimal solution."""
        from qiskit.quantum_info import Statevector

        from vqa_hgle.utils import maxcut_operator

        # Triangle graph (optimal cut = 2)
        edges = [(0, 1), (1, 2), (2, 0)]
        n_qubits = 3

        optimal_cut, optimal_bs = brute_force_maxcut(edges, n_qubits)
        print("\n=== MaxCut with RealAmplitudes ===")
        print(f"Graph: {n_qubits} nodes, {len(edges)} edges")
        print(f"Optimal cut: {optimal_cut}, bitstring: {optimal_bs}")

        cost_op = maxcut_operator(edges, n_qubits=n_qubits)
        ansatz = real_amplitudes(n_qubits, reps=2)
        sampler = StatevectorSampler()

        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op)

        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

        result = minimize(adaptive, x0, method="COBYLA", options={"maxiter": 100})

        # Extract solution
        opt_circuit = ansatz.assign_parameters(result.x)
        sv = Statevector(opt_circuit)
        probs = sv.probabilities_dict()
        best_bitstring = max(probs, key=probs.get)
        found_cut = get_cut_value(best_bitstring, edges)

        approx_ratio = found_cut / optimal_cut

        print(f"Found cut: {found_cut}, bitstring: {best_bitstring}")
        print(f"Approximation ratio: {approx_ratio:.3f}")
        print(f"Regime: {adaptive.selected_regime}")

        # Verify we find optimal or near-optimal solution
        assert approx_ratio >= 0.75, f"Approximation ratio {approx_ratio:.3f} < 0.75"


class TestEnergyConvergence:
    """Tests for energy convergence tracking."""

    def test_energy_history_recorded(self):
        """Test that energy history is recorded during optimization."""
        n_qubits = 3
        cost_op = create_ising_hamiltonian(n_qubits)

        ansatz = efficient_su2(n_qubits, reps=1)
        sampler = StatevectorSampler()

        hgle = HGLESampler(
            sampler,
            ansatz,
            cost_op,
            config=HGLEConfig(n_samples=512, rank=4),
        )

        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

        minimize(hgle, x0, method="COBYLA", options={"maxiter": 30})

        # Verify history is recorded
        assert len(hgle.energy_history) == hgle.eval_count
        assert len(hgle.kappa_history) == hgle.eval_count

        print("\n=== Energy History Test ===")
        print(f"Evaluations: {hgle.eval_count}")
        print(f"Energy history length: {len(hgle.energy_history)}")
        print(f"Initial energy: {hgle.energy_history[0]:.4f}")
        print(f"Final energy: {hgle.energy_history[-1]:.4f}")

    def test_energy_improves_over_iterations(self):
        """Test that energy generally improves during optimization."""
        n_qubits = 3
        cost_op = create_ising_hamiltonian(n_qubits)

        ansatz = real_amplitudes(n_qubits, reps=2)
        sampler = StatevectorSampler()

        hgle = HGLESampler(
            sampler,
            ansatz,
            cost_op,
            config=HGLEConfig(n_samples=1024, rank=5),
        )

        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

        minimize(hgle, x0, method="COBYLA", options={"maxiter": 50})

        initial_energy = hgle.energy_history[0]
        final_energy = hgle.energy_history[-1]

        # Find best energy in history
        best_energy = min(hgle.energy_history)

        print("\n=== Energy Convergence Test ===")
        print(f"Initial energy: {initial_energy:.4f}")
        print(f"Final energy: {final_energy:.4f}")
        print(f"Best energy: {best_energy:.4f}")
        print(f"Improvement: {initial_energy - best_energy:.4f}")

        # Energy should improve from initial
        assert best_energy < initial_energy, "Energy should improve during optimization"

    def test_kappa_history_recorded(self):
        """Test that compression ratio (kappa) history is recorded."""
        n_qubits = 4
        cost_op = create_ising_hamiltonian(n_qubits)

        ansatz = n_local(n_qubits, "ry", "cz", reps=1)
        sampler = StatevectorSampler()

        hgle = HGLESampler(
            sampler,
            ansatz,
            cost_op,
            config=HGLEConfig(n_samples=512, rank=5),
        )

        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

        minimize(hgle, x0, method="COBYLA", options={"maxiter": 20})

        assert len(hgle.kappa_history) > 0
        assert all(0 <= k <= 1 for k in hgle.kappa_history), "kappa should be in [0, 1]"

        print("\n=== Kappa History Test ===")
        print(f"Kappa values: min={min(hgle.kappa_history):.4f}, max={max(hgle.kappa_history):.4f}")
        print(f"Mean kappa: {np.mean(hgle.kappa_history):.4f}")

    def test_hes_history_with_diagnostics(self):
        """Test that HES diagnostics history is recorded when enabled."""
        n_qubits = 3
        cost_op = create_ising_hamiltonian(n_qubits)

        ansatz = efficient_su2(n_qubits, reps=1)
        sampler = StatevectorSampler()

        hgle = HGLESampler(
            sampler,
            ansatz,
            cost_op,
            config=HGLEConfig(n_samples=512, rank=4, track_diagnostics=True),
        )

        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

        minimize(hgle, x0, method="COBYLA", options={"maxiter": 20})

        assert len(hgle.hes_history) > 0, "HES history should be recorded"
        assert all(0 <= h <= 1 for h in hgle.hes_history), "HES should be in [0, 1]"

        print("\n=== HES History Test ===")
        print(f"HES values: min={min(hgle.hes_history):.3f}, max={max(hgle.hes_history):.3f}")
        print(f"Mean HES: {np.mean(hgle.hes_history):.3f}")

    def test_maxcut_convergence(self):
        """Test energy convergence for MaxCut problem."""

        from vqa_hgle.utils import maxcut_operator

        edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
        n_qubits = 4
        optimal_cut, _ = brute_force_maxcut(edges, n_qubits)

        cost_op = maxcut_operator(edges, n_qubits=n_qubits)
        ansatz = efficient_su2(n_qubits, reps=2)
        sampler = StatevectorSampler()

        hgle = HGLESampler(
            sampler,
            ansatz,
            cost_op,
            config=HGLEConfig(n_samples=1024, rank=6, track_diagnostics=True),
        )

        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

        result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 100})

        # Verify convergence data
        assert len(hgle.energy_history) > 0
        assert len(hgle.kappa_history) > 0

        # Check energy improved
        initial_energy = hgle.energy_history[0]
        best_energy = min(hgle.energy_history)

        print("\n=== MaxCut Convergence ===")
        print(f"Optimal cut: {optimal_cut}")
        print(f"Initial energy: {initial_energy:.4f}")
        print(f"Best energy: {best_energy:.4f}")
        print(f"Final energy: {result.fun:.4f}")
        print(f"Energy improvement: {initial_energy - best_energy:.4f}")

        assert best_energy < initial_energy, "Energy should improve"


class TestAnsatzComparison:
    """Compare HGLE performance across different ansatz types."""

    def test_compare_ansatz_types(self):
        """Compare energy optimization across different ansatz types."""
        n_qubits = 4
        cost_op = create_ising_hamiltonian(n_qubits)
        sampler = StatevectorSampler()

        ansatz_types = {
            "EfficientSU2": efficient_su2(n_qubits, reps=1),
            "RealAmplitudes": real_amplitudes(n_qubits, reps=1),
            "TwoLocal_ry_cz": n_local(n_qubits, "ry", "cz", reps=1),
        }

        results = {}

        print(f"\n=== Ansatz Comparison (n={n_qubits}) ===")
        print(f"{'Ansatz':<20} {'Params':<8} {'Final E':<12} {'Evals':<8}")
        print("-" * 50)

        for name, ansatz in ansatz_types.items():
            hgle = HGLESampler(
                sampler,
                ansatz,
                cost_op,
                config=HGLEConfig(n_samples=512, rank=5),
            )

            np.random.seed(42)
            x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

            result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 50})

            results[name] = {
                "params": ansatz.num_parameters,
                "energy": result.fun,
                "evals": hgle.eval_count,
            }

            print(f"{name:<20} {ansatz.num_parameters:<8} {result.fun:<12.4f} {hgle.eval_count:<8}")

        # All should produce reasonable results
        for _name, r in results.items():
            assert r["energy"] is not None
            assert r["evals"] > 0


class TestAdaptiveVsStandardHGLE:
    """Compare AdaptiveHGLE vs standard HGLESampler behavior.

    Note: AdaptiveHGLE is designed to auto-configure based on HES diagnostics,
    not necessarily to always outperform manual configurations. These tests
    validate that AdaptiveHGLE properly selects regimes and achieves reasonable
    optimization results.
    """

    def test_adaptive_selects_regime_and_optimizes(self):
        """AdaptiveHGLE should select a regime based on HES and optimize successfully.

        Validates that AdaptiveHGLE:
        1. Runs the pilot phase to compute HES diagnostics
        2. Selects an appropriate regime
        3. Achieves energy improvement during optimization
        """
        n_qubits = 4
        cost_op = create_ising_hamiltonian(n_qubits, coupling=1.0)
        sampler = StatevectorSampler()
        ansatz = efficient_su2(n_qubits, reps=2)

        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)
        maxiter = 60

        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op)

        # Get initial energy
        initial_energy = adaptive(x0.copy())

        # Now optimize
        result = minimize(adaptive, x0.copy(), method="COBYLA", options={"maxiter": maxiter})

        print("\n=== AdaptiveHGLE Regime Selection Test ===")
        print(f"Problem: {n_qubits}-qubit Ising model")
        print(f"Ansatz: EfficientSU2 (reps=2, {ansatz.num_parameters} params)")
        print("\nAdaptiveHGLE Results:")
        print(f"  Selected regime: {adaptive.selected_regime}")
        if adaptive.pilot_diagnostics:
            print(f"  Pilot HES: {adaptive.pilot_diagnostics.hes:.3f}")
            print(f"  Bottleneck: {adaptive.pilot_diagnostics.bottleneck}")
        print(f"  Initial energy: {initial_energy:.4f}")
        print(f"  Final energy: {result.fun:.4f}")
        print(f"  Evaluations: {adaptive.eval_count}")

        # Validate regime selection
        assert adaptive.is_initialized, "AdaptiveHGLE should be initialized after evaluation"
        assert adaptive.selected_regime in ["standard", "tuned", "aggressive", "alternative"], (
            f"Invalid regime: {adaptive.selected_regime}"
        )
        assert adaptive.pilot_diagnostics is not None, "Pilot diagnostics should be available"

        # Energy should improve from random initial point
        assert result.fun < initial_energy, (
            f"Energy should improve: final ({result.fun:.4f}) vs initial ({initial_energy:.4f})"
        )

    def test_adaptive_vs_standard_both_converge(self):
        """Both AdaptiveHGLE and HGLESampler should converge on the same problem.

        This test validates that both methods can optimize the same problem,
        without asserting which one performs better (that depends on problem specifics).
        """
        n_qubits = 4
        cost_op = create_ising_hamiltonian(n_qubits, coupling=0.5)
        sampler = StatevectorSampler()
        ansatz = real_amplitudes(n_qubits, reps=2, entanglement="linear")

        np.random.seed(123)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)
        maxiter = 80

        # AdaptiveHGLE
        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op)
        initial_energy_adaptive = adaptive(x0.copy())
        result_adaptive = minimize(
            adaptive, x0.copy(), method="COBYLA", options={"maxiter": maxiter}
        )

        # Standard HGLESampler
        standard = HGLESampler(sampler, ansatz, cost_op, config=HGLEConfig(n_samples=1024, rank=8))
        initial_energy_standard = standard(x0.copy())
        result_standard = minimize(
            standard, x0.copy(), method="COBYLA", options={"maxiter": maxiter}
        )

        print("\n=== AdaptiveHGLE vs Standard HGLESampler ===")
        print(f"Problem: {n_qubits}-qubit Ising model")
        print(f"Ansatz: RealAmplitudes (reps=2, {ansatz.num_parameters} params)")
        print("\nAdaptiveHGLE:")
        print(f"  Initial energy: {initial_energy_adaptive:.4f}")
        print(f"  Final energy: {result_adaptive.fun:.4f}")
        print(f"  Improvement: {initial_energy_adaptive - result_adaptive.fun:.4f}")
        print(f"  Selected regime: {adaptive.selected_regime}")
        print("\nStandard HGLESampler:")
        print(f"  Initial energy: {initial_energy_standard:.4f}")
        print(f"  Final energy: {result_standard.fun:.4f}")
        print(f"  Improvement: {initial_energy_standard - result_standard.fun:.4f}")

        # Both should show improvement
        assert result_adaptive.fun < initial_energy_adaptive, "AdaptiveHGLE should improve energy"
        assert result_standard.fun < initial_energy_standard, "Standard HGLE should improve energy"

    def test_adaptive_maxcut_converges(self):
        """AdaptiveHGLE should successfully optimize a MaxCut problem.

        Validates that AdaptiveHGLE can handle MaxCut Hamiltonians and achieve
        meaningful optimization results (energy improvement from random start).
        """
        from vqa_hgle.utils import maxcut_operator

        # Simple triangle graph (3 nodes, 3 edges)
        edges = [(0, 1), (1, 2), (0, 2)]
        n_qubits = 3
        cost_op = maxcut_operator(edges, n_qubits=n_qubits)

        # Brute force optimal
        best_cut = 0
        for x in range(2**n_qubits):
            bs = format(x, f"0{n_qubits}b")
            cut = sum(1 for i, j in edges if bs[i] != bs[j])
            best_cut = max(best_cut, cut)

        sampler = StatevectorSampler()
        # Use EfficientSU2 which is faster than QAOAAnsatz with StatevectorSampler
        ansatz = efficient_su2(n_qubits, reps=2)

        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)
        maxiter = 80

        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op)
        initial_energy = adaptive(x0.copy())

        result = minimize(adaptive, x0.copy(), method="COBYLA", options={"maxiter": maxiter})

        # Energy corresponds to negative of cut value
        cut_value = -result.fun
        approx_ratio = cut_value / best_cut if best_cut > 0 else 0

        print("\n=== AdaptiveHGLE MaxCut Convergence ===")
        print(f"Graph: triangle ({n_qubits} nodes, {len(edges)} edges)")
        print(f"Optimal cut: {best_cut}")
        print("\nAdaptiveHGLE Results:")
        print(f"  Selected regime: {adaptive.selected_regime}")
        print(f"  Initial energy: {initial_energy:.4f}")
        print(f"  Final energy: {result.fun:.4f}")
        print(f"  Energy improvement: {initial_energy - result.fun:.4f}")
        print(f"  Approx cut value: {cut_value:.2f}")
        print(f"  Approximation ratio: {approx_ratio:.3f}")

        # Should improve from initial random point
        assert result.fun < initial_energy, (
            f"Energy should improve: final ({result.fun:.4f}) vs initial ({initial_energy:.4f})"
        )

        # Validate regime selection occurred
        assert adaptive.selected_regime is not None, "Regime should be selected"
        assert adaptive.pilot_diagnostics is not None, "Pilot diagnostics should be available"


if __name__ == "__main__":
    print("Testing HGLE with different ansatz types...\n")

    # Run a few key tests
    test_efficientsu2 = TestEfficientSU2Ansatz()
    test_efficientsu2.test_hgle_sampler_with_efficientsu2()
    test_efficientsu2.test_optimization_with_efficientsu2()

    test_twolocal = TestTwoLocalAnsatz()
    test_twolocal.test_hgle_sampler_with_twolocal()

    test_realamp = TestRealAmplitudesAnsatz()
    test_realamp.test_hgle_sampler_with_realamplitudes()

    test_custom = TestCustomAnsatz()
    test_custom.test_hgle_with_custom_ansatz()

    test_compare = TestAnsatzComparison()
    test_compare.test_compare_ansatz_types()

    print("\n✓ All ansatz type tests completed!")
