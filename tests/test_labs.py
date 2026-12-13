# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for LABS (Low Autocorrelation Binary Sequences) support.

Tests cover:
- LABS energy and merit factor computation
- LABS Hamiltonian construction
- Higher-order feature extraction (4-body terms)
- LABSSystem class
- Integration with HGLESampler
"""

import numpy as np
import pytest
from qiskit.circuit.library import efficient_su2
from qiskit.primitives import StatevectorSampler
from scipy.optimize import minimize

from vqa_hgle import (
    HGLEConfig,
    HGLESampler,
    LABSSystem,
    build_higher_order_features,
    compute_higher_order_energy,
    extract_higher_order_structure,
    get_hamiltonian_locality,
    is_ising_hamiltonian,
)
from vqa_hgle.utils import (
    bitstring_to_sequence,
    brute_force_labs,
    labs_autocorrelation,
    labs_energy,
    labs_hamiltonian,
    labs_merit_factor,
    sequence_to_bitstring,
)
from vqa_hgle.utils.labs import build_labs_interactions, labs_interaction_count


class TestLABSUtilities:
    """Tests for LABS utility functions."""

    def test_autocorrelation_basic(self):
        """Test autocorrelation computation for simple sequences."""
        # Alternating sequence: [+1, -1, +1, -1, +1]
        seq = [1, -1, 1, -1, 1]

        # C_1 = 1*(-1) + (-1)*1 + 1*(-1) + (-1)*1 = -4
        assert labs_autocorrelation(seq, 1) == -4

        # C_2 = 1*1 + (-1)*(-1) + 1*1 = 3
        assert labs_autocorrelation(seq, 2) == 3

    def test_autocorrelation_all_same(self):
        """Test autocorrelation for constant sequence."""
        # All +1: [+1, +1, +1, +1]
        seq = [1, 1, 1, 1]

        # C_1 = 1*1 + 1*1 + 1*1 = 3
        assert labs_autocorrelation(seq, 1) == 3

        # C_2 = 1*1 + 1*1 = 2
        assert labs_autocorrelation(seq, 2) == 2

    def test_labs_energy_basic(self):
        """Test LABS energy computation."""
        # Alternating sequence has high autocorrelations -> high energy
        seq_alt = [1, -1, 1, -1]
        energy_alt = labs_energy(seq_alt)

        # Constant sequence has even higher autocorrelations
        seq_const = [1, 1, 1, 1]
        energy_const = labs_energy(seq_const)

        # Both should be positive (sum of squares)
        assert energy_alt > 0
        assert energy_const > 0

    def test_labs_energy_known_value(self):
        """Test LABS energy for a known sequence."""
        # n=5 sequence: [+1, +1, +1, -1, +1]
        seq = [1, 1, 1, -1, 1]

        # Manual computation:
        # C_1 = 1*1 + 1*1 + 1*(-1) + (-1)*1 = 0
        # C_2 = 1*1 + 1*(-1) + 1*1 = 1
        # C_3 = 1*(-1) + 1*1 = 0
        # C_4 = 1*1 = 1
        # E = 0 + 1 + 0 + 1 = 2
        assert labs_energy(seq) == 2

    def test_merit_factor(self):
        """Test merit factor computation."""
        seq = [1, 1, 1, -1, 1]  # n=5, E=2
        merit = labs_merit_factor(seq)

        # F = n² / (2*E) = 25 / 4 = 6.25
        assert abs(merit - 6.25) < 0.01

    def test_bitstring_sequence_conversion(self):
        """Test bitstring <-> sequence conversion."""
        bitstring = "01101"
        seq = bitstring_to_sequence(bitstring)

        # Qiskit bitstrings are reversed: bitstring[0] is qubit (n-1)
        # So for "01101": qubit 4=0, qubit 3=1, qubit 2=1, qubit 1=0, qubit 0=1
        # Reversed to get sequence[i] = spin of qubit i:
        # sequence = [spin(q0), spin(q1), spin(q2), spin(q3), spin(q4)]
        #          = [spin(1), spin(0), spin(1), spin(1), spin(0)]
        #          = [-1, +1, -1, -1, +1]
        expected = np.array([-1, 1, -1, -1, 1])
        np.testing.assert_array_equal(seq, expected)

        # Round-trip
        recovered = sequence_to_bitstring(seq)
        assert recovered == bitstring

    def test_autocorrelation_lag_out_of_range(self):
        """Lags outside [1, n-1] contribute nothing, by definition."""
        seq = [1, -1, 1, -1]
        assert labs_autocorrelation(seq, 0) == 0
        assert labs_autocorrelation(seq, len(seq)) == 0
        assert labs_autocorrelation(seq, len(seq) + 3) == 0

    def test_merit_factor_zero_energy_is_infinite(self):
        """A sequence with zero LABS energy (all autocorrelations zero) has
        an undefined/infinite merit factor rather than a division by zero.
        """
        # n=1: there are no valid lags (range(1, 1) is empty), so energy=0.
        seq = [1]
        assert labs_energy(seq) == 0
        assert labs_merit_factor(seq) == float("inf")

    def test_build_labs_interactions_basic(self):
        """4-body interaction tuples for a small n; count matches the
        locality breakdown reported by labs_interaction_count.
        """
        n = 5
        interactions = build_labs_interactions(n)

        assert len(interactions) > 0
        for interaction in interactions:
            assert len(interaction) == 4
            assert list(interaction) == sorted(interaction)
            assert all(0 <= idx < n for idx in interaction)

        counts = labs_interaction_count(n)
        assert len(interactions) == sum(counts.values())

    def test_build_labs_interactions_trivial_n(self):
        """n=2 has only k=1 and a single i, so no j>i pair exists."""
        assert build_labs_interactions(2) == []

    def test_labs_interaction_count_breakdown(self):
        """Sanity-check the locality breakdown against direct enumeration."""
        n = 6
        counts = labs_interaction_count(n)

        assert set(counts) == {"2-body", "3-body", "4-body"}
        assert all(v >= 0 for v in counts.values())
        assert counts["4-body"] > 0, "n=6 should have some 4-body interactions"

        total_pairs = sum(1 for k in range(1, n) for i in range(n - k) for j in range(i + 1, n - k))
        assert sum(counts.values()) == total_pairs

    def test_brute_force_small(self):
        """Test brute force solver for small n."""
        # n=5 should be fast
        best_energy, best_bitstring, merit = brute_force_labs(5)

        assert best_energy >= 0
        assert len(best_bitstring) == 5
        assert merit > 0

        # Verify the solution
        seq = bitstring_to_sequence(best_bitstring)
        assert labs_energy(seq) == best_energy


class TestLABSHamiltonian:
    """Tests for LABS Hamiltonian construction."""

    def test_hamiltonian_num_qubits(self):
        """Test Hamiltonian has correct number of qubits."""
        for n in [3, 5, 7]:
            H = labs_hamiltonian(n)
            assert H.num_qubits == n

    def test_hamiltonian_has_4body_terms(self):
        """Test that LABS Hamiltonian contains 4-body terms."""
        H = labs_hamiltonian(6)

        # Check for 4-body terms (exactly 4 Z's in the Pauli string)
        has_4body = False
        for pauli in H.paulis:
            z_count = str(pauli).count("Z")
            if z_count == 4:
                has_4body = True
                break

        assert has_4body, "LABS Hamiltonian should contain 4-body terms"

    def test_hamiltonian_locality(self):
        """Test get_hamiltonian_locality for LABS."""
        H = labs_hamiltonian(6)
        locality = get_hamiltonian_locality(H)

        # LABS has 4-body terms
        assert locality == 4

    def test_is_not_ising(self):
        """Test that LABS Hamiltonian is not a standard Ising Hamiltonian."""
        H = labs_hamiltonian(6)

        # LABS has > 2-local terms, so not Ising
        assert not is_ising_hamiltonian(H)

    def test_hamiltonian_energy_matches_direct(self):
        """Test that Hamiltonian energy matches direct LABS energy."""
        n = 5

        # Get Hamiltonian matrix
        H = labs_hamiltonian(n)
        H_matrix = H.to_matrix()

        # Test several bitstrings
        # Note: In Qiskit convention, bitstring[i] is value of qubit n-1-i
        # So we need to convert properly for the direct LABS calculation
        for bitstring in ["00000", "10101", "11100", "01010"]:
            # Direct LABS energy using Qiskit convention
            # qubit i has bit value bitstring[n-1-i]
            seq = [1 - 2 * int(bitstring[n - 1 - i]) for i in range(n)]
            direct_energy = labs_energy(seq)

            # Hamiltonian expectation value
            # State index is simply int(bitstring, 2) in Qiskit
            state_idx = int(bitstring, 2)
            hamiltonian_energy = np.real(H_matrix[state_idx, state_idx])

            assert abs(hamiltonian_energy - direct_energy) < 1e-10, (
                f"Energy mismatch for {bitstring}: "
                f"direct={direct_energy}, hamiltonian={hamiltonian_energy}"
            )


class TestHigherOrderFeatures:
    """Tests for higher-order feature extraction."""

    def test_extract_structure_4body(self):
        """Test extraction of 4-body interactions."""
        H = labs_hamiltonian(5)
        interactions, coefficients, n_qubits = extract_higher_order_structure(H)

        assert n_qubits == 5
        assert len(interactions) == len(coefficients)

        # Should have interactions of various localities
        localities = [len(i) for i in interactions]
        assert 4 in localities, "Should have 4-body interactions"

    def test_extract_structure_sorted(self):
        """Test that interactions are sorted by locality."""
        H = labs_hamiltonian(6)
        interactions, _, _ = extract_higher_order_structure(H)

        localities = [len(i) for i in interactions]

        # Should be non-decreasing
        for i in range(1, len(localities)):
            assert localities[i] >= localities[i - 1]

    def test_build_features_basic(self):
        """Test building higher-order features."""
        interactions = [(0,), (1,), (0, 1), (0, 1, 2, 3)]
        counts = {"0000": 100, "1010": 200, "1111": 150}

        A, _energies = build_higher_order_features(counts, interactions)

        assert A.shape == (3, 4)  # 3 bitstrings, 4 features

    def test_feature_values_4body(self):
        """Test that 4-body feature values are correct."""
        # Single 4-body interaction
        interactions = [(0, 1, 2, 3)]
        counts = {"0000": 1}  # All spins +1

        A, _ = build_higher_order_features(counts, interactions)

        # s_0 * s_1 * s_2 * s_3 = (+1) * (+1) * (+1) * (+1) = +1
        assert A[0, 0] == 1.0

        # Test with mixed spins
        counts = {"1010": 1}  # spins: -1, +1, -1, +1
        A, _ = build_higher_order_features(counts, interactions)

        # s_0 * s_1 * s_2 * s_3 = (-1) * (+1) * (-1) * (+1) = +1
        assert A[0, 0] == 1.0

        counts = {"1000": 1}  # spins: -1, +1, +1, +1
        A, _ = build_higher_order_features(counts, interactions)

        # s_0 * s_1 * s_2 * s_3 = (-1) * (+1) * (+1) * (+1) = -1
        assert A[0, 0] == -1.0

    def test_compute_higher_order_energy(self):
        """Test energy computation with higher-order terms."""
        interactions = [(0,), (1,), (0, 1), (0, 1, 2, 3)]
        coefficients = np.array([1.0, 2.0, 0.5, 1.0])

        bitstring = "0000"  # All spins +1
        energy = compute_higher_order_energy(bitstring, interactions, coefficients)

        # E = 1*1 + 2*1 + 0.5*1 + 1*1 = 4.5
        assert abs(energy - 4.5) < 1e-10


class TestLABSSystem:
    """Tests for LABSSystem class."""

    def test_creation(self):
        """Test creating a LABSSystem."""
        system = LABSSystem(n=7)

        assert system.n == 7
        assert system.n_qubits == 7
        assert system.n_features > 0

    def test_feature_map(self):
        """Test LABSSystem feature map."""
        system = LABSSystem(n=5)

        features = system.feature_map("01010")
        assert len(features) == system.n_features

    def test_evaluate_bitstring(self):
        """Test LABSSystem bitstring evaluation."""
        system = LABSSystem(n=5)

        result = system.evaluate_bitstring("01010")

        assert "energy" in result
        assert "merit_factor" in result
        assert "sequence" in result
        assert result["energy"] >= 0

    def test_interaction_counts(self):
        """Test interaction count breakdown."""
        system = LABSSystem(n=6)
        counts = system.get_interaction_counts()

        assert "4-body" in counts
        assert counts["4-body"] > 0  # LABS should have 4-body terms

    def test_repr(self):
        """Test string representation."""
        system = LABSSystem(n=5)
        repr_str = repr(system)

        assert "LABSSystem" in repr_str
        assert "n=5" in repr_str


class TestLABSWithHGLE:
    """Integration tests for LABS with HGLE."""

    def test_hgle_sampler_with_labs(self):
        """Test HGLESampler works with LABS Hamiltonian."""
        n = 5
        H = labs_hamiltonian(n)

        # Use EfficientSU2 ansatz
        ansatz = efficient_su2(n, reps=1)
        sampler = StatevectorSampler()

        hgle = HGLESampler(
            sampler,
            ansatz,
            H,
            config=HGLEConfig(n_samples=256, rank=4),
        )

        # Verify higher-order detection
        assert hgle.is_higher_order, "LABS should be detected as higher-order"
        assert hgle.locality == 4, "LABS should have locality 4"
        assert hgle.interactions is not None, "Higher-order should have interactions"

        # Try a single evaluation
        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)
        energy = hgle(x0)

        # Should return a finite energy
        assert np.isfinite(energy), f"Energy should be finite, got {energy}"

        # Verify history is tracked
        assert len(hgle.energy_history) == 1
        assert len(hgle.kappa_history) == 1

    def test_hgle_sampler_ising_still_works(self):
        """Test that standard Ising Hamiltonians still work correctly."""
        from vqa_hgle.utils import maxcut_operator

        edges = [(0, 1), (1, 2), (2, 0)]
        n = 3
        H = maxcut_operator(edges, n_qubits=n)

        ansatz = efficient_su2(n, reps=1)
        sampler = StatevectorSampler()

        hgle = HGLESampler(
            sampler,
            ansatz,
            H,
            config=HGLEConfig(n_samples=256, rank=4),
        )

        # Verify Ising detection
        assert not hgle.is_higher_order, "MaxCut should not be higher-order"
        assert hgle.locality == 2, "MaxCut should have locality 2"
        assert hgle.interactions is None, "Ising should not have interactions attr"

        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)
        energy = hgle(x0)

        assert np.isfinite(energy)

    def test_labs_optimization_small(self):
        """Test optimizing a small LABS instance."""
        n = 5

        # Get optimal solution for comparison
        best_energy, _best_bitstring, _ = brute_force_labs(n)

        H = labs_hamiltonian(n)
        ansatz = efficient_su2(n, reps=2)
        sampler = StatevectorSampler()

        hgle = HGLESampler(
            sampler,
            ansatz,
            H,
            config=HGLEConfig(n_samples=512, rank=8),
        )

        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

        result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 100})

        # Should improve from random initialization
        initial_energy = hgle.energy_history[0]
        final_energy = result.fun

        print(f"\n=== LABS Optimization (n={n}) ===")
        print(f"Optimal energy: {best_energy}")
        print(f"Initial energy: {initial_energy:.2f}")
        print(f"Final energy: {final_energy:.2f}")
        print(f"Improvement: {initial_energy - final_energy:.2f}")

        assert final_energy < initial_energy, "Optimization should improve energy"

    def test_labs_diagnostics_tracked(self):
        """Test that diagnostics are properly tracked for LABS."""
        n = 5
        H = labs_hamiltonian(n)
        ansatz = efficient_su2(n, reps=1)
        sampler = StatevectorSampler()

        hgle = HGLESampler(
            sampler,
            ansatz,
            H,
            config=HGLEConfig(n_samples=256, rank=6, track_diagnostics=True),
        )

        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

        # Run a few evaluations
        for _ in range(3):
            hgle(x0)

        # Verify diagnostics
        assert len(hgle.hes_history) == 3, "Should have HES for each evaluation"
        assert len(hgle.kappa_history) == 3, "Should have kappa for each evaluation"

        for hes in hgle.hes_history:
            assert 0 <= hes <= 1, f"HES should be in [0,1], got {hes}"

        for kappa in hgle.kappa_history:
            assert 0 <= kappa <= 1, f"Kappa should be in [0,1], got {kappa}"


class TestHigherOrderErrors:
    """Test error handling for higher-order features."""

    def test_reject_x_terms(self):
        """Test that X terms are rejected."""
        from qiskit.quantum_info import SparsePauliOp

        # Hamiltonian with X term
        H = SparsePauliOp.from_list([("XZZI", 1.0), ("ZZII", 0.5)])

        with pytest.raises(ValueError, match="non-Z terms"):
            extract_higher_order_structure(H)

    def test_reject_y_terms(self):
        """Test that Y terms are rejected."""
        from qiskit.quantum_info import SparsePauliOp

        H = SparsePauliOp.from_list([("YZZI", 1.0)])

        with pytest.raises(ValueError, match="non-Z terms"):
            extract_higher_order_structure(H)

    def test_reject_excessive_locality(self):
        """Test that terms exceeding max_locality are rejected."""
        from qiskit.quantum_info import SparsePauliOp

        # 5-body term
        H = SparsePauliOp.from_list([("ZZZZZ", 1.0)])

        with pytest.raises(ValueError, match="5-local"):
            extract_higher_order_structure(H, max_locality=4)

    def test_labs_system_invalid_n(self):
        """Test LABSSystem rejects invalid n."""
        with pytest.raises(ValueError):
            LABSSystem(n=1)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
