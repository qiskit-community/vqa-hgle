"""Problem-specific system definitions for HGLE.

This module provides the SystemDefinition protocol and problem-specific
implementations (MaxCut, MIS) that define how feature vectors and
coefficient vectors are constructed for different optimization problems.

The key insight is that different problems have different feature mappings:
- MaxCut: Features are [1, Z_i, Z_i*Z_j] with coefficients for edge cuts
- MIS: Features are [1, Z_i, Z_i*Z_j] with penalty-adjusted coefficients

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
from .maxcut import MaxCutSystem
from .mis import MISSystem

__all__ = [
    "SystemDefinition",
    "MaxCutSystem",
    "MISSystem",
]
