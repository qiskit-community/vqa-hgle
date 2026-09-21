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

"""DFO trust-region optimization algorithm.

This module implements the main trust-region loop for derivative-free
optimization using quadratic interpolation models.

Original implementation by Anahita Hassanzadeh (The Climate Corporation).
Based on: A.R. Conn, K. Scheinberg, and L.N. Vicente.
          Introduction to Derivative-Free Optimization. SIAM, 2009.

License: BSD-3-Clause
Copyright (c) 2016, The Climate Corporation
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import reduce
from typing import TYPE_CHECKING

import numpy as np
from scipy import linalg as LA

from .quad_frob import quad_frob
from .trust_sub import trust_sub

if TYPE_CHECKING:
    from numpy.typing import NDArray


@dataclass
class DFOParams:
    """Parameters for the DFO trust region algorithm.

    Attributes:
        init_delta: Initial trust region radius.
        tol_delta: Minimum trust region radius for termination.
        max_delta: Maximum trust region radius.
        gamma1: Trust region contraction factor (when step rejected).
        gamma2: Trust region expansion factor (when step very successful).
        eta0: Minimum ratio for step acceptance (ared/pred > eta0).
        eta1: Threshold for successful step.
        eta2: Threshold for very successful step (triggers expansion).
        tol_f: Tolerance on predicted reduction for termination.
        tol_norm_g: Tolerance on gradient norm for termination.
        tol_norm_H: Tolerance on Hessian norm (below this, use steepest descent).
        maxfev: Maximum number of function evaluations.
        min_del_crit: Critical delta threshold for sample set cleanup.
        min_s_crit: Critical step norm threshold for sample set cleanup.
        stop_callback: Optional zero-argument callable checked at the
            top of every outer iteration; if it returns ``True``, the
            loop breaks immediately (before building this iteration's
            quadratic model or spending any evaluations on it) rather
            than continuing on to ``maxfev``. Same intent as
            :class:`~qiskit_addon_hgle.optimizers.qfi.QFIParams`'s
            field of the same name: lets a caller interrupt one
            ``dfo_tr()`` call from state it tracks outside this
            function. ``None`` (default) disables this entirely.
    """

    init_delta: float = 1.0
    tol_delta: float = 1e-10
    max_delta: float = 100.0
    gamma1: float = 0.8
    gamma2: float = 1.5
    eta0: float = 0.0
    eta1: float = 0.25
    eta2: float = 0.75
    tol_f: float = 1e-15
    tol_norm_g: float = 1e-15
    tol_norm_H: float = 1e-10
    maxfev: int = 1000
    min_del_crit: float = 1e-8
    min_s_crit: float = 0.1
    stop_callback: Callable[[], bool] | None = None


@dataclass
class DFOResult:
    """Result from DFO optimization.

    Attributes:
        x: Optimal point found.
        fun: Function value at optimal point.
        iteration: Number of iterations performed.
        iter_suc: Number of successful iterations.
        func_eval: Total function evaluations.
        delta: Final trust region radius.
        history: Iteration history if tracking was enabled.
        stopped_early: True if the loop broke because ``stop_callback``
            returned ``True``, rather than by gradient/step-size
            convergence or exhausting ``maxfev``. Callers deriving
            their own convergence flag from ``delta``/``iteration``
            (as :class:`~qiskit_addon_hgle.DFOTrustRegion` does) should
            treat this as an override to False, since a callback-driven
            stop can otherwise look identical to a genuine small-delta
            convergence.
    """

    x: NDArray[np.float64]
    fun: float
    iteration: int
    iter_suc: int
    func_eval: int
    delta: float
    history: list[dict] = field(default_factory=list)
    stopped_early: bool = False


def _build_initial_sample(
    x_initial: NDArray[np.float64],
    delta: float,
    sample_gen: str = "auto",
) -> tuple[NDArray[np.float64], int]:
    """Build initial sample set around starting point.

    Args:
        x_initial: Starting point (n, 1).
        delta: Trust region radius.
        sample_gen: Sample generation method ('auto' for coordinate directions).

    Returns:
        Tuple of (Y, nY) where Y is (n, m) sample matrix and nY is number of points.
    """
    n = x_initial.shape[0]

    if sample_gen == "auto":
        # Generate 2n+1 points: center + coordinate directions
        Y = np.tile(x_initial, (1, 2 * n)) + (0.5 * delta * np.hstack((np.eye(n), -np.eye(n))))
        Y = np.hstack((x_initial, Y))
    else:
        raise ValueError("sample_gen must be 'auto'")

    nY = Y.shape[1]
    return (Y, nY)


def _shift_sort_points(
    x: NDArray[np.float64],
    Y: NDArray[np.float64],
    nY: int,
    f_values: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Shift points relative to current best and sort by distance.

    Args:
        x: Current best point.
        Y: Sample points matrix.
        nY: Number of sample points.
        f_values: Function values at sample points.

    Returns:
        Tuple of (Ynorms, Y, f_values) sorted by distance from x.
    """
    Ynorms = Y - np.tile(x, (1, nY))
    Ynorms = np.sqrt(np.sum(Ynorms**2, axis=0))
    index = np.argsort(Ynorms)
    Ynorms = Ynorms[index]
    Y = Y[:, index]
    f_values = f_values[index]
    return (Ynorms, Y, f_values)


def dfo_tr(
    bb_func: Callable[[NDArray[np.float64]], float],
    x_initial: NDArray[np.float64],
    params: DFOParams | None = None,
    *,
    verbosity: int = 0,
    track_history: bool = False,
) -> DFOResult:
    """Run DFO trust-region optimization.

    Minimizes a black-box function using a derivative-free trust-region
    method with quadratic interpolation models.

    Args:
        bb_func: Black-box objective function f(x) -> float.
            Input x is (n,) or (n, 1) array.
        x_initial: Starting point (n,) array.
        params: Algorithm parameters. Uses defaults if None.
        verbosity: 0 for silent, 1 for iteration output.
        track_history: If True, record iteration history.

    Returns:
        DFOResult with optimal point and convergence info.

    Example:
        >>> def rosenbrock(x):
        ...     return (1 - x[0])**2 + 100*(x[1] - x[0]**2)**2
        >>> x0 = np.array([0.0, 0.0])
        >>> result = dfo_tr(rosenbrock, x0)
        >>> print(f"Optimal: {result.x}, f={result.fun}")
    """
    if params is None:
        params = DFOParams()

    # Extract parameters
    delta = params.init_delta
    tol_delta = params.tol_delta
    max_delta = params.max_delta
    gamma1 = params.gamma1
    gamma2 = params.gamma2
    max_iter = params.maxfev
    eta0 = params.eta0
    eta2 = params.eta2
    tol_f = params.tol_f
    tol_norm_g = params.tol_norm_g
    tol_norm_H = params.tol_norm_H
    min_del_crit = params.min_del_crit
    min_s_crit = params.min_s_crit
    stop_callback = params.stop_callback

    n = x_initial.shape[0]
    maxY = (n + 1) * (n + 2) / 2
    minY = n + 1

    iteration = iter_suc = func_eval = 0
    history: list[dict] = []

    # Reshape to column vector
    x_initial = x_initial.reshape((n, 1))

    # Build initial sample set
    Y_init, nY = _build_initial_sample(x_initial, delta, "auto")
    # Annotate as general-shape arrays: both are reassigned below with results
    # of hstack/vstack/fancy-indexing whose inferred shape differs from the
    # initial 2-D literal, which newer numpy stubs reject as a shape mismatch.
    Y: NDArray[np.float64] = Y_init
    f_values: NDArray[np.float64] = np.empty((nY, 1))

    # Evaluate initial sample set
    for i in range(nY):
        point = Y[:, i].flatten()
        f_values[i] = bb_func(point)
        func_eval += 1

    # Find best point
    ind_f_sort = np.argsort(f_values[:, 0])[0]
    x = Y[:, ind_f_sort].reshape(n, 1)
    f = float(f_values[ind_f_sort][0])

    if verbosity:
        print("\n Iteration Report \n")
        print("|it |suc|  objective  | TR_radius  |    rho    | |Y|  \n")
        print(f"| {iteration} |---| {f:0.6f} | {delta:0.6f} | --------- | {nY} \n")

    normg = float("inf")

    stopped_early = False
    while True:
        if stop_callback is not None and stop_callback():
            stopped_early = True
            break

        success = 0

        # Build quadratic model
        H, g = quad_frob(Y, f_values)
        normg = float(LA.norm(g))

        # Check gradient convergence
        if normg <= tol_norm_g or delta < tol_delta:
            break

        # Solve trust region subproblem
        if LA.norm(H, "fro") > tol_norm_H:
            s, val = trust_sub(g, H, delta)
            s = s.reshape(n, 1)
        else:
            # Use steepest descent if Hessian is nearly zero
            g_flat = g.flatten()
            s = -(delta / normg) * g_flat
            s = s.reshape(n, 1)
            # Compute predicted reduction: g.T @ s + 0.5 * s.T @ H @ s
            # Use .item() to extract scalar from potentially nested arrays
            quad_term = reduce(np.dot, [s.T, H, s])
            linear_term = np.dot(g.T, s)
            val = float(np.asarray(linear_term).item() + 0.5 * np.asarray(quad_term).item())

        fmod = f + val

        # Check predicted reduction
        if abs(val) < tol_f or iteration > max_iter:
            break

        # Trial point
        xtrial = x + s

        # Evaluate trial point
        ftrue = float(bb_func(xtrial.flatten()))
        func_eval += 1

        # Compute ratio of actual to predicted reduction
        pred = f - fmod
        ared = f - ftrue

        if abs(pred) > 1e-15:
            rho = ared / pred
        else:
            rho = 0.0 if ared <= 0 else 1.0

        # Update based on ratio
        if rho >= eta0 and f - ftrue > 0:
            success = 1
            iter_suc += 1
            x = xtrial.copy()
            f = ftrue
            if rho >= eta2:
                delta = min(gamma2 * delta, max_delta)
        else:
            if nY >= minY:
                delta = gamma1 * delta

        iteration += 1

        if track_history:
            history.append(
                {
                    "iteration": iteration,
                    "success": bool(success),
                    "f": f,
                    "delta": delta,
                    "rho": rho,
                    "nY": nY,
                    "x": x.flatten().copy(),
                    "norm_g": normg,
                }
            )

        if verbosity:
            print(f"| {iteration} | {success} | {f:.6f} | {delta:0.6f} | {rho:0.6f} | {nY} \n")
            print(x.T, "\n")

        # Sort sample set by distance from current best
        Ynorms, Y, f_values = _shift_sort_points(x, Y, nY, f_values)

        # Update sample set
        if success:
            reached_max = nY >= maxY

            if reached_max:
                # Replace farthest point
                Y[:, nY - 1] = xtrial.flatten()
                f_values[nY - 1] = ftrue
            else:
                # Add new point
                nY = nY + 1
                Y = np.hstack((Y, xtrial))
                f_values = np.vstack((f_values, np.array([[ftrue]])))
        else:
            if nY >= maxY:
                # Replace farthest point if trial is closer
                if LA.norm(xtrial - x) <= Ynorms[nY - 1]:
                    Y[:, nY - 1] = xtrial.flatten()
                    f_values[nY - 1] = ftrue
            else:
                # Add trial point even if unsuccessful
                nY = nY + 1
                Y = np.hstack((Y, xtrial))
                f_values = np.vstack((f_values, np.array([[ftrue]])))

        # Re-sort after update
        Ynorms, Y, f_values = _shift_sort_points(x, Y, nY, f_values)

        # Clean up sample set if trust region is very small
        if delta < min_del_crit and LA.norm(s) < min_s_crit:
            selection = np.where(Ynorms < delta * 100)
            Y = Y[:, selection[0]]
            f_values = f_values[selection]
            nY = Y.shape[1]

    if verbosity:
        print("*****************REPORT************************\n")
        print(f"Norm of the gradient of the model is {normg}.\n")
        print("***************Final Report**************\n")
        print("|iter | #success| #fevals| final fvalue | final tr_radius|\n")
        print(f"| {iteration} |    {iter_suc}   |   {func_eval}   |   {f}   |  {delta}  \n")

    return DFOResult(
        x=x.flatten(),
        fun=f,
        iteration=iteration,
        iter_suc=iter_suc,
        func_eval=func_eval,
        delta=delta,
        history=history,
        stopped_early=stopped_early,
    )
