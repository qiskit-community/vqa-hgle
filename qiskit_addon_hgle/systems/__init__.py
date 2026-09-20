# This code is a Qiskit project.
#
# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Problem-specific system definitions for HGLE.

This module provides the SystemDefinition protocol and problem-specific
implementations (MaxCut, MIS, LABS) that define how feature vectors and
coefficient vectors are constructed for different optimization problems.

The key insight is that different problems have different feature mappings:
- MaxCut: Features are [Z_i, Z_i*Z_j] with coefficients for edge cuts
- MIS: Features are [Z_i, Z_i*Z_j] with penalty-adjusted coefficients
- LABS: Features are [Z_i, Z_i*Z_j, Z_i*Z_j*Z_k*Z_l] for 4-body interactions

Example:
    >>> from qiskit_addon_hgle.systems import MaxCutSystem
    >>>
    >>> # Create system for a graph
    >>> system = MaxCutSystem(n_qubits=4, edges=[(0,1), (1,2), (2,3), (3,0)])
    >>>
    >>> # Get coefficient vector for HGLE
    >>> coeffs = system.hamiltonian_coefficient_vector()
    >>>
    >>> # Get feature map for a bitstring
    >>> features = system.feature_map("0101")
"""

from .base import SystemDefinition
from .labs import LABSSystem
from .maxcut import MaxCutSystem
from .mis import MISSystem

__all__ = [
    "LABSSystem",
    "MISSystem",
    "MaxCutSystem",
    "SystemDefinition",
]
