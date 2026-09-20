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

"""DFO-based trust-region optimizer for HGLE.

This module provides a wrapper around the vendored DFO algorithm
that matches the interface of HGLETrustRegion.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .optimizers.dfo import DFOParams, dfo_tr
from .trust_region import TrustRegionResult

if TYPE_CHECKING:
    from numpy.typing import NDArray

# DFO requires O(n^2) evaluations for quadratic model building.
# Beyond this threshold, COBYLA or gradient-based methods are recommended.
HIGH_DIM_THRESHOLD = 50


@dataclass
class DFOConfig:
    """Configuration for DFO trust-region optimizer.

    This matches the DFO algorithm parameters with names more consistent
    with HGLETrustRegion's TrustRegionConfig.

    Attributes:
        initial_radius: Initial trust region radius (delta).
        max_radius: Maximum trust region radius.
        min_radius: Minimum trust region radius for termination.
        shrink_factor: Trust region contraction factor (gamma1).
        expand_factor: Trust region expansion factor (gamma2).
        eta_reject: Minimum ratio for step acceptance.
        eta_accept: Threshold for successful step.
        eta_good: Threshold for very successful step (triggers expansion).
        func_tol: Tolerance on predicted reduction for termination.
        gradient_tol: Tolerance on gradient norm for termination.
        max_iterations: Maximum number of function evaluations.
        stop_callback: Optional zero-argument callable checked at the
            top of every outer iteration; a ``True`` return breaks
            the loop immediately instead of continuing to
            ``max_iterations``. See
            :class:`~qiskit_addon_hgle.optimizers.dfo.DFOParams`'s
            field of the same name. ``None`` (default) disables this
            entirely.
    """

    initial_radius: float = 1.0
    max_radius: float = 100.0
    min_radius: float = 1e-10
    shrink_factor: float = 0.8
    expand_factor: float = 1.5
    eta_reject: float = 0.0
    eta_accept: float = 0.25
    eta_good: float = 0.75
    func_tol: float = 1e-10
    gradient_tol: float = 1e-4
    max_iterations: int = 1000
    stop_callback: Callable[[], bool] | None = None

    def to_dfo_params(self) -> DFOParams:
        """Convert to DFOParams for the underlying algorithm."""
        return DFOParams(
            init_delta=self.initial_radius,
            max_delta=self.max_radius,
            tol_delta=self.min_radius,
            gamma1=self.shrink_factor,
            gamma2=self.expand_factor,
            eta0=self.eta_reject,
            eta1=self.eta_accept,
            eta2=self.eta_good,
            tol_f=self.func_tol,
            tol_norm_g=self.gradient_tol,
            maxfev=self.max_iterations,
            stop_callback=self.stop_callback,
        )


class DFOTrustRegion:
    """DFO-based trust-region optimizer for HGLE.

    Uses the Conn-Scheinberg-Vicente DFO algorithm with:
    - Frobenius norm minimization for quadratic interpolation model
    - Eigenvalue-based trust-region subproblem solver
    - Proper sample set geometry management

    This is more sophisticated than HGLETrustRegion's simple probe-based
    approach and can be more robust on difficult optimization landscapes.

    Args:
        objective: Objective function to minimize.
        n_params: Number of parameters.
        config: DFO configuration.

    Example:
        >>> dfo = DFOTrustRegion(hgle_sampler, n_params=4)
        >>> result = dfo.minimize(x0)
        >>> print(f"Optimal value: {result.optimal_value:.4f}")

    Reference:
        A.R. Conn, K. Scheinberg, and L.N. Vicente.
        Introduction to Derivative-Free Optimization.
        SIAM, Philadelphia, 2009.
    """

    def __init__(
        self,
        objective: Callable[[NDArray], float],
        n_params: int,
        config: DFOConfig | None = None,
    ):
        self.objective = objective
        self.n_params = n_params
        self.config = config or DFOConfig()

        # Issue dimension warning for high-dimensional problems
        if n_params > HIGH_DIM_THRESHOLD:
            initial_evals = 2 * n_params + 1
            max_sample_set = (n_params + 1) * (n_params + 2) // 2
            warnings.warn(
                f"DFO is designed for low-dimensional problems (n < {HIGH_DIM_THRESHOLD}). "
                f"With n_params={n_params}, the initial sample set requires {initial_evals} "
                f"evaluations, and the quadratic model can grow to {max_sample_set} points. "
                f"Consider using COBYLA or a gradient-based optimizer (SPSA, L-BFGS-B) "
                f"for better scaling with high-dimensional problems.",
                UserWarning,
                stacklevel=2,
            )

    def minimize(
        self,
        x0: NDArray[np.float64],
        *,
        track_history: bool = False,
        verbosity: int = 0,
    ) -> TrustRegionResult:
        """Run DFO trust-region optimization.

        Args:
            x0: Initial parameter values.
            track_history: Whether to track parameter/value history.
            verbosity: 0 for silent, 1 for iteration output.

        Returns:
            TrustRegionResult with optimal parameters and convergence info.
        """
        params = DFOParams() if self.config is None else self.config.to_dfo_params()

        result = dfo_tr(
            bb_func=self.objective,
            x_initial=x0,
            params=params,
            verbosity=verbosity,
            track_history=track_history,
        )

        converged = not result.stopped_early and (
            result.delta < params.tol_delta or result.iteration < params.maxfev - 1
        )

        param_history = None
        value_history = None
        radius_history = None

        if track_history and result.history:
            param_history = [h["x"] for h in result.history]
            value_history = [h["f"] for h in result.history]
            radius_history = [h["delta"] for h in result.history]

            if param_history:
                param_history.insert(0, x0.copy())
            if value_history:
                value_history.insert(0, self.objective(x0))
            if radius_history:
                radius_history.insert(0, params.init_delta)

        return TrustRegionResult(
            optimal_params=result.x,
            optimal_value=result.fun,
            n_iterations=result.iteration,
            converged=converged,
            param_history=param_history,
            value_history=value_history,
            radius_history=radius_history,
        )
