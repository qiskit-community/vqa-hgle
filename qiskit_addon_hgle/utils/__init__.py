# This code is a Qiskit project.
#
# (C) Copyright IBM 2024.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Utility functions for qiskit-addon-hgle."""

from .graphs import graph_to_ising_operator, maxcut_operator
from .labs import (
    labs_hamiltonian,
    labs_energy,
    labs_merit_factor,
    labs_autocorrelation,
    brute_force_labs,
    bitstring_to_sequence,
    sequence_to_bitstring,
)

__all__ = [
    # Graph utilities
    "graph_to_ising_operator",
    "maxcut_operator",
    # LABS utilities
    "labs_hamiltonian",
    "labs_energy",
    "labs_merit_factor",
    "labs_autocorrelation",
    "brute_force_labs",
    "bitstring_to_sequence",
    "sequence_to_bitstring",
]
