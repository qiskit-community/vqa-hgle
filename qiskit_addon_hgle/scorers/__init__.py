"""Diagnostic scorers for multi-fidelity compression.

This module provides composable diagnostic scorers that compute
individual metrics used by weight policies:

- CQSScorer: Compression Quality Score (1 - κ_r)
- VRSScorer: Variance Reduction Score (σ_D² / σ_i²)
- BDSScorer: Bias Detection Score (deviation from direct)
- EESScorer: Exploration-Exploitation Score (optimization phase)
- LSSScorer: Landscape Smoothness Score (gradient consistency)

Scorers are designed to be composable - combine them to build
custom diagnostic pipelines for different use cases.

Example:
    >>> from qiskit_addon_hgle.scorers import CQSScorer, VRSScorer, EESScorer
    >>>
    >>> scorers = [CQSScorer(), VRSScorer(warmup=15), EESScorer()]
    >>> scores = {}
    >>> for scorer in scorers:
    ...     scores.update(scorer.compute(policy_input))
    >>> print(scores)  # {"cqs_svd": 0.9, "vrs_svd": 2.0, "ees": 0.3, ...}
"""

from .base import DiagnosticScorer
from .bds import BDSScorer
from .cqs import CQSScorer
from .ees import EESScorer
from .lss import LSSScorer
from .vrs import VRSScorer

__all__ = [
    "DiagnosticScorer",
    "CQSScorer",
    "VRSScorer",
    "BDSScorer",
    "EESScorer",
    "LSSScorer",
]
