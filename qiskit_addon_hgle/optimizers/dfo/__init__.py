"""DFO (Derivative-Free Optimization) algorithm.

This package contains a vendored implementation of the DFO algorithm
by A. Conn, K. Scheinberg, and L. Vicente, originally implemented
by Anahita Hassanzadeh at The Climate Corporation.

The DFO algorithm is a model-based trust-region method that:
- Builds quadratic interpolation models using Frobenius norm minimization
- Solves trust-region subproblems using eigenvalue decomposition
- Manages sample set geometry for well-poisedness

Original source: https://github.com/TheClimateCorporation/dfo-algorithm
License: BSD-3-Clause

References:
    A.R. Conn, K. Scheinberg, and L.N. Vicente.
    Introduction to Derivative-Free Optimization.
    SIAM, Philadelphia, 2009.
"""

from .dfo_tr import DFOParams, DFOResult, dfo_tr
from .quad_frob import quad_frob
from .trust_sub import trust_sub

__all__ = [
    "DFOParams",
    "DFOResult",
    "dfo_tr",
    "quad_frob",
    "trust_sub",
]
