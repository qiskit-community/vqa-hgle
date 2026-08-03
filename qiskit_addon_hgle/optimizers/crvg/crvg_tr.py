"""Core CRVG (Coordinate-Recycled Variance-reduced Gradient) algorithm.

A SPIDER/STORM-style recursive gradient estimator using structured Hadamard
probing directions in place of Gaussian SPSA directions:

1. Every epoch, compute a full gradient snapshot ``v`` at the current point.
2. Take one step using that exact snapshot.
3. For the remaining ``n - 1`` inner steps, instead of recomputing a full
   gradient, probe a single structured direction (a row of a Hadamard
   matrix, cycled via a random permutation) and correct the running
   gradient estimate by the *change* in the directional derivative between
   the old and new points: ``v <- v + g_current - g_prev``.

This is a standalone, dependency-free port of the ``optimize_crvg_3circ``
benchmark routine: it operates purely on a black-box objective
``x -> float`` plus a caller-supplied full-gradient function, with no
knowledge of Qiskit, HGLE, or any particular gradient estimator. The
:mod:`qiskit_addon_hgle.crvg_trust_region` module wraps this for use as an
HGLE optimizer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

import numpy as np
from scipy.linalg import hadamard

if TYPE_CHECKING:
    from numpy.typing import NDArray


@dataclass
class CRVGParams:
    """Parameters for the CRVG algorithm.

    Attributes:
        learning_rate: Step size applied to the recursive gradient estimate.
        epsilon: Finite-difference step size for the directional-derivative
            corrections computed along Hadamard probe directions.
        clip_value: Element-wise clipping bound applied to every gradient
            estimate (snapshot and recursive corrections alike).
        maxfev: Maximum number of objective (black-box) evaluations.
        tol_f: Stop early if the best-so-far value fails to improve by more
            than this amount for ``patience`` consecutive epochs. A single
            non-improving epoch is expected even on a converging run against
            a noisy/sampled objective (e.g. HGLE's leverage-weighted energy
            estimator), so convergence requires sustained stagnation rather
            than one unlucky epoch.
        patience: Number of consecutive non-improving epochs required before
            declaring convergence.
    """

    learning_rate: float = 0.05
    epsilon: float = 0.05
    clip_value: float = 2.0
    maxfev: int = 1000
    tol_f: float = 1e-12
    patience: int = 5


@dataclass
class CRVGResult:
    """Result of running :func:`crvg_tr`.

    Attributes:
        x: Best parameter vector found.
        fun: Objective value at ``x``.
        nfev: Number of objective evaluations consumed.
        nit: Number of completed epochs (snapshot refreshes).
        converged: Whether the budget was not exhausted (i.e. the run
            stopped due to the ``tol_f`` stagnation criterion rather than
            hitting ``maxfev``).
        history: Per-evaluation trace (only populated if
            ``track_history=True``); each entry is ``{"x", "f"}``.
    """

    x: NDArray[np.float64]
    fun: float
    nfev: int
    nit: int
    converged: bool
    history: list[dict] = field(default_factory=list)


def crvg_tr(
    bb_func: Callable[[NDArray], float],
    x_initial: NDArray[np.float64],
    grad_func: Callable[[NDArray], NDArray] | None = None,
    params: CRVGParams | None = None,
    *,
    track_history: bool = False,
) -> CRVGResult:
    """Run the CRVG optimization loop.

    Args:
        bb_func: Black-box objective ``x -> float``.
        x_initial: Initial parameter vector.
        grad_func: Full-gradient function ``x -> NDArray`` used for the
            once-per-epoch snapshot. If ``None``, a central finite
            difference (computed via ``bb_func`` alone, ``2n`` extra
            evaluations per epoch) is used instead.
        params: CRVG algorithm parameters.
        track_history: Whether to record every evaluated point.

    Returns:
        CRVGResult with the best point found and evaluation accounting.
    """
    params = params or CRVGParams()
    x0 = np.asarray(x_initial, dtype=np.float64)
    n = len(x0)

    next_pow2 = 1 << max(n - 1, 0).bit_length()
    hadamard_matrix = hadamard(next_pow2)

    lr = params.learning_rate
    eps = params.epsilon
    clip = params.clip_value

    def full_gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
        if grad_func is not None:
            return np.asarray(grad_func(x), dtype=np.float64)
        grad = np.zeros(n)
        for i in range(n):
            shift = np.zeros(n)
            shift[i] = eps
            grad[i] = (bb_func(x + shift) - bb_func(x - shift)) / (2 * eps)
        return grad

    grad_evals_per_snapshot = n if grad_func is not None else 2 * n

    theta_t = x0.copy()
    nfev = 0
    history: list[dict] = []

    def record(x: NDArray[np.float64], f: float) -> None:
        if track_history:
            history.append({"x": x.copy(), "f": f})

    best_x = theta_t.copy()
    best_f = bb_func(theta_t)
    nfev += 1
    record(best_x, best_f)

    epoch = 0
    converged = False
    last_epoch_best = best_f
    stall_count = 0

    while nfev < params.maxfev:
        epoch += 1
        cost_snapshot_point = bb_func(theta_t)
        nfev += 1
        record(theta_t, cost_snapshot_point)
        if cost_snapshot_point < best_f:
            best_f = cost_snapshot_point
            best_x = theta_t.copy()

        v_t = full_gradient(theta_t)
        v_t = np.clip(v_t, -clip, clip)
        nfev += grad_evals_per_snapshot

        if nfev >= params.maxfev:
            break

        indices = np.random.permutation(next_pow2)

        theta_prev = theta_t.copy()
        c_prev = cost_snapshot_point

        theta_t = theta_prev - lr * v_t
        c_t = bb_func(theta_t)
        nfev += 1
        record(theta_t, c_t)
        if c_t < best_f:
            best_f = c_t
            best_x = theta_t.copy()

        for i in range(1, n):
            if nfev + 3 > params.maxfev:
                break

            delta_t = hadamard_matrix[indices[i % next_pow2], :n]

            c_t_plus = bb_func(theta_t + eps * delta_t)
            c_prev_plus = bb_func(theta_prev + eps * delta_t)
            nfev += 2

            g_current = (c_t_plus - c_t) / eps * delta_t
            g_prev = (c_prev_plus - c_prev) / eps * delta_t

            v_t = g_current - g_prev + v_t
            v_t = np.clip(v_t, -clip, clip)

            theta_next = theta_t - lr * v_t

            theta_prev = theta_t.copy()
            c_prev = c_t
            theta_t = theta_next.copy()

            c_t = bb_func(theta_t)
            nfev += 1
            record(theta_t, c_t)
            if c_t < best_f:
                best_f = c_t
                best_x = theta_t.copy()

        if abs(last_epoch_best - best_f) < params.tol_f:
            stall_count += 1
            if stall_count >= params.patience:
                converged = True
                break
        else:
            stall_count = 0
        last_epoch_best = best_f

    return CRVGResult(
        x=best_x,
        fun=best_f,
        nfev=nfev,
        nit=epoch,
        converged=converged,
        history=history,
    )
