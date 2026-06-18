"""Tests for problem-specific system definitions."""

import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from qiskit_addon_hgle.systems import MaxCutSystem, MISSystem


class TestMaxCutSystem:
    """Tests for MaxCutSystem."""

    def test_basic_creation(self):
        """Test creating a MaxCut system."""
        system = MaxCutSystem(4, [(0, 1), (1, 2), (2, 3), (3, 0)])

        assert system.n_qubits == 4
        assert len(system.edges) == 4
        assert system.effective_size() == 9  # 1 + 4 + 4

    def test_weighted_edges(self):
        """Test MaxCut with weighted edges."""
        edges = [(0, 1, 2.0), (1, 2, 1.5), (2, 0, 0.5)]
        system = MaxCutSystem(3, edges)

        assert len(system.weighted_edges) == 3
        assert sum(w for _, _, w in system.weighted_edges) == 4.0

    def test_feature_map_shape(self):
        """Test feature map returns correct shape."""
        system = MaxCutSystem(4, [(0, 1), (1, 2)])

        features = system.feature_map("0101")

        assert len(features) == 7  # 1 + 4 + 2
        assert features[0] == 1.0  # constant

    def test_feature_map_spin_values(self):
        """Test feature map computes spins correctly."""
        system = MaxCutSystem(3, [(0, 1)])

        features = system.feature_map("010")

        assert features[1] == 1.0   # s_0: bit=0 -> spin=+1
        assert features[2] == -1.0  # s_1: bit=1 -> spin=-1
        assert features[3] == 1.0   # s_2: bit=0 -> spin=+1
        assert features[4] == -1.0  # s_0*s_1 = +1 * -1 = -1

    def test_coefficient_vector(self):
        """Test coefficient vector structure."""
        edges = [(0, 1, 2.0), (1, 2, 1.0)]
        system = MaxCutSystem(3, edges)

        coeffs = system.hamiltonian_coefficient_vector()

        assert len(coeffs) == 6  # 1 + 3 + 2
        assert coeffs[0] == -1.5  # -0.5 * (2.0 + 1.0)
        assert np.all(coeffs[1:4] == 0)  # no local fields
        assert coeffs[4] == 1.0   # 0.5 * 2.0
        assert coeffs[5] == 0.5   # 0.5 * 1.0

    def test_energy_computation(self):
        """Test energy matches cut value (negated)."""
        system = MaxCutSystem(3, [(0, 1), (1, 2), (0, 2)])

        # Bitstring "010" has spin [+1, -1, +1]
        # Cut: edges (0,1) and (1,2) are cut, edge (0,2) is not
        # Cut value = 2
        energy = system.compute_energy("010")
        cut = system.cut_value("010")

        assert cut == 2.0
        assert np.isclose(energy, -cut)

    def test_cut_value(self):
        """Test cut value computation."""
        system = MaxCutSystem(4, [(0, 1), (1, 2), (2, 3), (3, 0)])

        # "0011" partitions {0,1} vs {2,3}
        # Cut edges: (1,2), (3,0) -> cut value = 2
        cut = system.cut_value("0011")
        assert cut == 2.0

        # "0101" partitions {0,2} vs {1,3}
        # All edges cut -> cut value = 4
        cut = system.cut_value("0101")
        assert cut == 4.0

    def test_energy_matches_negative_cut(self):
        """Test that energy computation gives -cut_value (for minimization)."""
        system = MaxCutSystem(3, [(0, 1), (1, 2)])

        # Verify the energy matches -cut_value for all bitstrings
        for i in range(8):
            bs = format(i, "03b")
            energy = system.compute_energy(bs)
            cut = system.cut_value(bs)
            assert np.isclose(energy, -cut), f"bs={bs}: energy={energy}, cut={cut}"

    def test_build_feature_matrix(self):
        """Test feature matrix construction."""
        system = MaxCutSystem(3, [(0, 1)])
        counts = {"000": 100, "010": 50, "111": 150}

        A, energies, counts_arr = system.build_feature_matrix(counts)

        assert A.shape == (3, 5)  # 3 bitstrings, 1+3+1 features
        assert len(energies) == 3
        assert len(counts_arr) == 3
        assert sum(counts_arr) == 300


class TestMISSystem:
    """Tests for MISSystem."""

    def test_basic_creation(self):
        """Test creating an MIS system."""
        system = MISSystem(4, [(0, 1), (1, 2), (2, 3)], penalty=2.0)

        assert system.n_qubits == 4
        assert len(system.edges) == 3
        assert system.penalty == 2.0
        assert system.effective_size() == 8  # 1 + 4 + 3

    def test_feature_map_shape(self):
        """Test feature map returns correct shape."""
        system = MISSystem(4, [(0, 1), (1, 2), (2, 3)])

        features = system.feature_map("0101")

        assert len(features) == 8  # 1 + 4 + 3
        assert features[0] == 1.0

    def test_coefficient_vector_structure(self):
        """Test MIS coefficient vector structure matches hgle_qaoa."""
        system = MISSystem(4, [(0, 1), (1, 2)], penalty=2.0)

        coeffs = system.hamiltonian_coefficient_vector()

        assert len(coeffs) == 7  # 1 + 4 + 2
        assert coeffs[0] == 0.0  # constant term is 0 in hgle_qaoa

        # Node 0: degree 1 -> 0.5 - 0.25*2*1 = 0.0
        assert np.isclose(coeffs[1], 0.0)
        # Node 1: degree 2 -> 0.5 - 0.25*2*2 = -0.5
        assert np.isclose(coeffs[2], -0.5)
        # Node 2: degree 1 -> 0.5 - 0.25*2*1 = 0.0
        assert np.isclose(coeffs[3], 0.0)
        # Node 3: degree 0 -> 0.5 - 0.25*2*0 = 0.5
        assert np.isclose(coeffs[4], 0.5)

        # Coupling: 0.25 * p = 0.5
        assert np.isclose(coeffs[5], 0.5)
        assert np.isclose(coeffs[6], 0.5)

    def test_is_independent_set(self):
        """Test independent set validation."""
        system = MISSystem(4, [(0, 1), (1, 2), (2, 3)])

        assert system.is_independent_set("0000")
        assert system.is_independent_set("1010")  # {0, 2} independent
        assert system.is_independent_set("0101")  # {1, 3} independent
        assert not system.is_independent_set("1100")  # {0, 1} adjacent
        assert not system.is_independent_set("0110")  # {1, 2} adjacent

    def test_set_size(self):
        """Test set size computation."""
        system = MISSystem(4, [(0, 1)])

        assert system.set_size("0000") == 0
        assert system.set_size("1000") == 1
        assert system.set_size("1010") == 2
        assert system.set_size("1111") == 4

    def test_hamiltonian_construction(self):
        """Test Hamiltonian is constructed correctly."""
        system = MISSystem(3, [(0, 1), (1, 2)], penalty=2.0)
        H = system.get_hamiltonian()

        # Verify expectation values match energy computation
        for i in range(8):
            bs = format(i, "03b")
            sv = Statevector.from_label(bs)
            expectation = sv.expectation_value(H)

            expected_energy = system.compute_energy(bs)

            assert np.isclose(np.real(expectation), expected_energy, atol=1e-10)


class TestSystemComparison:
    """Tests comparing MaxCut and MIS systems."""

    def test_same_feature_structure(self):
        """Test that MaxCut and MIS have same feature structure."""
        edges = [(0, 1), (1, 2)]

        maxcut = MaxCutSystem(3, edges)
        mis = MISSystem(3, edges)

        for bs in ["000", "010", "101", "111"]:
            mc_feat = maxcut.feature_map(bs)
            mis_feat = mis.feature_map(bs)

            assert np.allclose(mc_feat, mis_feat)

    def test_different_coefficients(self):
        """Test that MaxCut and MIS have different coefficient vectors."""
        edges = [(0, 1), (1, 2)]

        maxcut = MaxCutSystem(3, edges)
        mis = MISSystem(3, edges, penalty=2.0)

        mc_coeffs = maxcut.hamiltonian_coefficient_vector()
        mis_coeffs = mis.hamiltonian_coefficient_vector()

        assert not np.allclose(mc_coeffs, mis_coeffs)

    def test_effective_size_equal(self):
        """Test effective size is the same for both."""
        edges = [(0, 1), (1, 2), (2, 3)]

        maxcut = MaxCutSystem(4, edges)
        mis = MISSystem(4, edges)

        assert maxcut.effective_size() == mis.effective_size()
