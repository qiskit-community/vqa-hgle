# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for features module."""

import numpy as np
import pytest
from qiskit.quantum_info import SparsePauliOp

from vqa_hgle.features import (
    build_ising_features,
    build_ising_features_with_counts,
    compute_ising_energy,
    extract_ising_structure,
)


class TestBuildIsingFeatures:
    """Tests for build_ising_features function."""

    def test_simple_case(self):
        """Test with a simple 3-qubit case."""
        counts = {"000": 100, "111": 100}
        edges = [(0, 1), (1, 2)]

        A, E = build_ising_features(counts, edges)

        assert A.shape == (2, 5)
        assert len(E) == 2

    def test_spin_encoding(self):
        """Test that spins are correctly encoded (+1 for 0, -1 for 1)."""
        counts = {"000": 1}
        edges = []

        A, _ = build_ising_features(counts, edges)

        assert np.allclose(A[0], [1, 1, 1])

    def test_spin_encoding_ones(self):
        """Test spin encoding for all ones."""
        counts = {"111": 1}
        edges = []

        A, _ = build_ising_features(counts, edges)

        assert np.allclose(A[0], [-1, -1, -1])

    def test_zz_features(self):
        """Test ZZ interaction features."""
        # Bitstring "01" in Qiskit convention: qubit 1 = 0, qubit 0 = 1
        # After reversing: spins[0] = -1 (qubit 0 = 1), spins[1] = +1 (qubit 1 = 0)
        counts = {"01": 1}
        edges = [(0, 1)]

        A, _ = build_ising_features(counts, edges)

        assert A.shape == (1, 3)
        assert A[0, 0] == -1  # spin of qubit 0 (from reversed bitstring)
        assert A[0, 1] == 1  # spin of qubit 1 (from reversed bitstring)
        assert A[0, 2] == -1  # spin[0] * spin[1] = -1 * 1 = -1

    def test_sqrt_count_weighting(self):
        """Test that rows are weighted by sqrt(count)."""
        counts = {"00": 4, "11": 1}
        edges = []

        A, _ = build_ising_features(counts, edges)

        row_norms = np.linalg.norm(A, axis=1)
        assert np.isclose(row_norms[0] / row_norms[1], 2.0)

    def test_energy_computation(self):
        """Test energy computation with coefficients."""
        counts = {"00": 1, "11": 1}
        edges = [(0, 1)]
        coefficients = np.array([0.0, 0.0, 1.0])

        _A, E = build_ising_features(counts, edges, coefficients)

        assert np.isclose(E[0], 1.0)
        assert np.isclose(E[1], 1.0)

    def test_empty_counts(self):
        """Test with empty counts."""
        counts = {}
        edges = [(0, 1)]

        A, E = build_ising_features(counts, edges)

        assert A.shape[0] == 0
        assert len(E) == 0


class TestBuildIsingFeaturesWithCounts:
    """Tests for build_ising_features_with_counts function."""

    def test_returns_counts_array(self):
        """Test that counts array is returned."""
        counts = {"00": 50, "11": 100}
        edges = [(0, 1)]

        _A, _E, counts_arr = build_ising_features_with_counts(counts, edges)

        assert len(counts_arr) == 2
        assert set(counts_arr) == {50, 100}

    def test_unweighted_features(self):
        """Test that features are unweighted."""
        counts = {"00": 100}
        edges = []

        A, _, _ = build_ising_features_with_counts(counts, edges)

        assert np.allclose(A[0], [1, 1])


class TestExtractIsingStructure:
    """Tests for extract_ising_structure function."""

    def test_zz_terms(self):
        """Test extraction of ZZ terms."""
        op = SparsePauliOp.from_list([("ZZI", 0.5), ("IZZ", 0.3)])

        edges, _coeffs = extract_ising_structure(op)

        assert len(edges) == 2
        assert (0, 1) in edges or (1, 0) in edges
        assert (1, 2) in edges or (2, 1) in edges

    def test_z_terms(self):
        """Test extraction of single Z terms (local fields)."""
        op = SparsePauliOp.from_list([("ZII", 0.1), ("IZI", 0.2), ("IIZ", 0.3)])

        edges, coeffs = extract_ising_structure(op)

        assert len(edges) == 0
        assert len(coeffs) == 3
        assert np.isclose(coeffs[0], 0.3)
        assert np.isclose(coeffs[1], 0.2)
        assert np.isclose(coeffs[2], 0.1)

    def test_mixed_terms(self):
        """Test extraction with both Z and ZZ terms."""
        op = SparsePauliOp.from_list([("ZI", 0.1), ("ZZ", 0.5)])

        edges, coeffs = extract_ising_structure(op)

        assert len(edges) == 1
        assert len(coeffs) == 3

    def test_rejects_x_terms(self):
        """Test that X terms are rejected."""
        op = SparsePauliOp.from_list([("XI", 0.5)])

        with pytest.raises(ValueError, match="non-Ising"):
            extract_ising_structure(op)

    def test_rejects_y_terms(self):
        """Test that Y terms are rejected."""
        op = SparsePauliOp.from_list([("YI", 0.5)])

        with pytest.raises(ValueError, match="non-Ising"):
            extract_ising_structure(op)

    def test_rejects_higher_order(self):
        """Test that higher-order Z terms are rejected."""
        op = SparsePauliOp.from_list([("ZZZ", 0.5)])

        with pytest.raises(ValueError, match="higher-order"):
            extract_ising_structure(op)

    def test_identity_term_ignored(self):
        """Test that identity terms are ignored."""
        op = SparsePauliOp.from_list([("II", 1.0), ("ZZ", 0.5)])

        edges, _coeffs = extract_ising_structure(op)

        assert len(edges) == 1

    def test_coefficient_accumulation(self):
        """Test that duplicate terms have coefficients accumulated."""
        op = SparsePauliOp.from_list([("ZZ", 0.3), ("ZZ", 0.2)])

        edges, coeffs = extract_ising_structure(op)

        assert len(edges) == 1
        assert np.isclose(coeffs[-1], 0.5)


class TestComputeIsingEnergy:
    """Tests for compute_ising_energy function."""

    def test_all_aligned(self):
        """Test energy with all spins aligned."""
        bitstring = "000"
        edges = [(0, 1), (1, 2)]
        coefficients = np.array([0, 0, 0, 1, 1])

        energy = compute_ising_energy(bitstring, edges, coefficients)

        assert np.isclose(energy, 2.0)

    def test_antiferromagnetic(self):
        """Test energy with alternating spins."""
        bitstring = "010"
        edges = [(0, 1), (1, 2)]
        coefficients = np.array([0, 0, 0, 1, 1])

        energy = compute_ising_energy(bitstring, edges, coefficients)

        assert np.isclose(energy, -2.0)

    def test_with_local_fields(self):
        """Test energy with local fields."""
        bitstring = "00"
        edges = []
        coefficients = np.array([0.5, 0.5])

        energy = compute_ising_energy(bitstring, edges, coefficients)

        assert np.isclose(energy, 1.0)
