"""Weight policies for multi-fidelity compression.

This module provides the WeightPolicy protocol and implementations for
computing adaptive weights in multi-fidelity HGLE compression.

The policy abstraction separates "how to weight strategies" from
"what strategies to combine", enabling:
- Independent testing of weight logic
- Easy composition of custom configurations
- Swappable policies (CSS, fixed, bandit, RL)

Example:
    >>> from qiskit_addon_hgle.policies import CSSWeightPolicy, PolicyInput
    >>>
    >>> policy = CSSWeightPolicy()
    >>> inp = PolicyInput(
    ...     energies={"svd": -5.0, "parity": -4.9, "direct": -5.1},
    ...     kappas={"svd": 0.1, "parity": 0.0, "direct": 0.0},
    ...     iteration=50,
    ...     total_budget=100,
    ...     best_energy=-6.0,
    ... )
    >>> output = policy.update(inp)
    >>> print(output.weights)
"""

from .base import PolicyInput, PolicyOutput, WeightPolicy
from .css_policy import CSSWeightPolicy
from .fixed_policy import FixedWeightPolicy

__all__ = [
    "PolicyInput",
    "PolicyOutput",
    "WeightPolicy",
    "CSSWeightPolicy",
    "FixedWeightPolicy",
]
