"""Problem-specific system definitions for HGLE.

This module provides the SystemDefinition protocol and problem-specific
implementations (MaxCut, MIS, LABS, MarketSplit) that define how feature
vectors and coefficient vectors are constructed for different optimization
problems.

The key insight is that different problems have different feature mappings:
- MaxCut: Features are [Z_i, Z_i*Z_j] with coefficients for edge cuts
- MIS: Features are [Z_i, Z_i*Z_j] with penalty-adjusted coefficients
- LABS: Features are [Z_i, Z_i*Z_j, Z_i*Z_j*Z_k*Z_l] for 4-body interactions
- MarketSplit: Features are [Z_i*Z_j] for balanced partitioning

Example:
    >>> from qiskit_addon_hgle.systems import MaxCutSystem, LABSSystem, MarketSplitSystem
    >>>
    >>> # Create system for a graph
    >>> system = MaxCutSystem(n_qubits=4, edges=[(0,1), (1,2), (2,3), (3,0)])
    >>>
    >>> # Get coefficient vector for HGLE
    >>> coeffs = system.hamiltonian_coefficient_vector()
    >>>
    >>> # Get feature map for a bitstring
    >>> features = system.feature_map("0101")
    >>>
    >>> # LABS system with 4-body interactions
    >>> labs = LABSSystem(n=7)
    >>> print(labs.n_features)  # Includes 4-body terms
    >>>
    >>> # Market Split system for number partitioning
    >>> market = MarketSplitSystem(values=[3, 1, 1, 2, 2, 1])
    >>> print(market.target_sum)  # 5.0 (half of 10)
"""

from .base import SystemDefinition
from .maxcut import MaxCutSystem
from .mis import MISSystem
from .labs import LABSSystem
from .market_split import MarketSplitSystem

__all__ = [
    "SystemDefinition",
    "MaxCutSystem",
    "MISSystem",
    "LABSSystem",
    "MarketSplitSystem",
]
