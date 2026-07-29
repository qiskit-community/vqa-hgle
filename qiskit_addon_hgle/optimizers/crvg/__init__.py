"""CRVG (Coordinate-Recycled Variance-reduced Gradient) algorithm.

A SPIDER/STORM-style recursive variance-reduced gradient method using
structured Hadamard probing directions, ported from the
``optimize_crvg_3circ`` benchmark routine.

References:
    C. Fang, C.J. Li, Z. Lin, and T. Zhang. SPIDER: Near-Optimal
    Non-Convex Optimization via Stochastic Path-Integrated Differential
    Estimator. NeurIPS, 2018.

    A. Cutkosky and F. Orabona. Momentum-Based Variance Reduction in
    Non-Convex SGD. NeurIPS, 2019.
"""

from .crvg_tr import CRVGParams, CRVGResult, crvg_tr

__all__ = [
    "CRVGParams",
    "CRVGResult",
    "crvg_tr",
]
