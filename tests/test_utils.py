# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for utility functions."""

import pytest

from vqa_hgle.utils.graphs import graph_to_ising_operator, maxcut_operator


class TestMaxcutOperator:
    """Tests for maxcut_operator function."""

    def test_simple_edge(self):
        """Test with a single edge."""
        edges = [(0, 1)]

        op = maxcut_operator(edges)

        assert op.num_qubits == 2
        assert len(op) > 0

    def test_triangle(self):
        """Test with a triangle graph."""
        edges = [(0, 1), (1, 2), (0, 2)]

        op = maxcut_operator(edges)

        assert op.num_qubits == 3

    def test_weighted_edges(self):
        """Test with weighted edges."""
        edges = [(0, 1, 0.5), (1, 2, 1.5)]

        op = maxcut_operator(edges)

        assert op.num_qubits == 3

    def test_explicit_n_qubits(self):
        """Test with explicit n_qubits."""
        edges = [(0, 1)]

        op = maxcut_operator(edges, n_qubits=5)

        assert op.num_qubits == 5

    def test_empty_edges_raises(self):
        """Test that empty edges raises error."""
        with pytest.raises(ValueError):
            maxcut_operator([])

    def test_maxcut_energy_correct(self):
        """Test that MaxCut energy is computed correctly."""
        edges = [(0, 1)]
        op = maxcut_operator(edges)

        from qiskit.quantum_info import Statevector

        state_00 = Statevector.from_label("00")
        state_01 = Statevector.from_label("01")

        energy_00 = state_00.expectation_value(op).real
        energy_01 = state_01.expectation_value(op).real

        assert energy_01 < energy_00


class TestGraphToIsingOperator:
    """Tests for graph_to_ising_operator function."""

    def test_simple_coupling(self):
        """Test with a single coupling."""
        edges = [(0, 1, 0.5)]

        op = graph_to_ising_operator(edges)

        assert op.num_qubits == 2

    def test_with_local_fields(self):
        """Test with local fields."""
        edges = [(0, 1)]
        local_fields = [0.1, -0.1]

        op = graph_to_ising_operator(edges, local_fields=local_fields)

        assert op.num_qubits == 2

    def test_local_fields_only(self):
        """Test with only local fields."""
        local_fields = [0.1, 0.2, 0.3]

        op = graph_to_ising_operator([], local_fields=local_fields)

        assert op.num_qubits == 3

    def test_empty_raises(self):
        """Test that empty input raises error."""
        with pytest.raises(ValueError):
            graph_to_ising_operator([])

    def test_unweighted_edges(self):
        """Test with unweighted edges."""
        edges = [(0, 1), (1, 2)]

        op = graph_to_ising_operator(edges)

        assert op.num_qubits == 3

    def test_explicit_n_qubits(self):
        """Test with explicit n_qubits."""
        edges = [(0, 1)]
        local_fields = [0.1]

        op = graph_to_ising_operator(edges, local_fields=local_fields, n_qubits=5)

        assert op.num_qubits == 5

    def test_local_fields_extended(self):
        """Test that local fields are extended with zeros."""
        edges = [(0, 1), (1, 2), (2, 3)]
        local_fields = [0.1]

        op = graph_to_ising_operator(edges, local_fields=local_fields)

        assert op.num_qubits == 4

    def test_zero_coefficients_ignored(self):
        """Test that zero coefficients are handled."""
        edges = [(0, 1, 0.0)]
        local_fields = [0.0, 0.1]

        op = graph_to_ising_operator(edges, local_fields=local_fields)

        assert op.num_qubits == 2


class TestOperatorCompatibility:
    """Tests for compatibility with HGLE extraction."""

    def test_maxcut_extractable(self):
        """Test that maxcut operator works with extract_ising_structure."""
        from vqa_hgle.features import extract_ising_structure

        edges = [(0, 1), (1, 2), (0, 2)]
        op = maxcut_operator(edges)

        extracted_edges, coeffs = extract_ising_structure(op)

        assert len(extracted_edges) == 3
        assert len(coeffs) > 0

    def test_ising_extractable(self):
        """Test that Ising operator works with extract_ising_structure."""
        from vqa_hgle.features import extract_ising_structure

        edges = [(0, 1, 0.5), (1, 2, 0.3)]
        local_fields = [0.1, 0.0, -0.1]
        op = graph_to_ising_operator(edges, local_fields=local_fields)

        extracted_edges, coeffs = extract_ising_structure(op)

        assert len(extracted_edges) == 2
        assert len(coeffs) == 5
