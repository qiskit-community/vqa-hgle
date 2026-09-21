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

"""QFI-shaped trust-region optimizer.

Implements the trust-region method of ``qfi_trust_region_vqa``: the local
model is built from an exact per-axis sinusoid fit (see :mod:`axis_model`)
rather than an interpolated quadratic, and the trust-region constraint is
an ellipsoid shaped by the Quantum Fisher Information matrix ``F(theta)``
(the Fubini-Study/Bures metric) instead of a Euclidean ball:

    min_d   g^T d + 0.5 * d^T M d
    s.t.    d^T F d <= Delta^2

where ``g_j = D_j`` and ``M = diag(-B_j)`` come from the per-axis sinusoid
fits (``A_j + B_j*cos(theta_j) + D_j*sin(theta_j)``), and ``F`` is supplied
by the caller (kept Qiskit-free here, matching the ``optimizers/`` package
convention already used by ``dfo_tr``).

Note on a known pitfall in the paper's own reference code: naively building
``M = diag(abs(B_j))`` silently flips the curvature sign whenever
``B_j > 0`` (a locally dome-shaped axis), routing the interior Newton step
down a descent direction of the *wrong* local model. This implementation
uses the honest sign convention ``M_jj = -B_j`` and checks positivity
directly rather than via ``abs()``.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import cast

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

from .axis_model import fit_axis_model, fit_axis_model_adaptive
from .gp_surrogate import GPSurrogate, warm_start_points

_NULLSPACE_TOL = 1e-10


@dataclass
class QFIParams:
    """Parameters for the QFI trust-region algorithm.

    Attributes:
        init_delta: Initial trust-region radius (in the QFI metric).
        max_delta: Maximum allowed trust-region radius.
        tol_delta: Convergence/stopping tolerance on the trust-region
            radius.
        eta_low: Ratio threshold below which a step is rejected and the
            radius shrinks.
        eta_high: Ratio threshold above which the radius expands (only
            when the step also reached the ellipsoid boundary).
        shrink_factor: Multiplicative radius shrink factor.
        expand_factor: Multiplicative radius expand factor.
        tol_norm_g: Stop if ``||g||`` falls below this tolerance.
        maxfev: Maximum number of outer iterations.
        boundary_tol: Relative tolerance used to decide whether a step
            reached the ellipsoid boundary (``d^T F d >= (1-tol)*Delta^2``).
        axis_shift: Shift used for the per-axis probe evaluations.
        check_axis_model: If ``True``, verify the exact-sinusoid model
            assumption at every axis on the first iteration (one extra
            objective evaluation per axis) and raise
            :class:`AxisModelMismatchError` if it is violated, rather
            than silently reporting spurious convergence. See that
            error's docstring -- this is the only way to detect a
            parameter (e.g. a QAOA mixer/cost angle shared across
            several native gates) for which the fitted gradient ``D`` is
            identically zero by construction, not because the true
            gradient is small.
        axis_model_residual_tol: Absolute mismatch tolerance for the
            ``check_axis_model`` check.
        harmonic_aware: If ``True``, replace the fixed 3-probe per-axis
            sinusoid fit with :func:`.axis_model.fit_axis_model_adaptive`,
            which grows the fitted harmonic order per axis until the
            gradient estimate converges. This makes the optimizer
            applicable to ansatze where a parameter enters through more
            than one native gate (e.g. QAOA's shared mixer/cost angles),
            at a real per-axis cost that scales with that axis's true
            harmonic bandwidth (up to ``2*harmonic_max+1`` evaluations)
            rather than the fixed 3 evaluations of the VQE-style model --
            see that function's docstring for the cost/correctness
            tradeoff and when it is and is not worth paying. Mutually
            exclusive with ``check_axis_model`` in effect: when
            ``harmonic_aware`` is set, the model is fit correctly rather
            than merely checked, so no mismatch is ever raised.
        harmonic_min: Starting harmonic order for ``harmonic_aware`` fits.
        harmonic_max: Hard cap on the harmonic order for ``harmonic_aware``
            fits, bounding worst-case per-axis cost to
            ``2*harmonic_max+1`` evaluations.
        harmonic_convergence_tol: Relative-change tolerance on the
            gradient estimate between successive harmonic-order doublings
            that signals convergence, for ``harmonic_aware`` fits.
        max_workers: If set, fit axes concurrently in a
            ``ThreadPoolExecutor`` of this size (``harmonic_aware`` fits
            only -- see ``_fit_gradient_and_diagonal_model``), and run
            ``qfi_func(x)`` on a background thread overlapping that fit,
            since neither depends on the other's result within one outer
            iteration. Safe because each axis's fit only reads ``x`` and
            calls ``bb_func``/``qfi_func`` -- both expected to release the
            GIL during their actual simulator work (e.g. Aer's compiled
            sampler) -- with no cross-axis shared state in this branch.
            Produces bit-identical ``g``/``m_diag``/``qfi`` to the
            sequential path, just faster on a machine with spare cores.
            ``None`` (default) preserves the exact original sequential
            behavior.
        axes_per_iteration: If set, refit only this many axes per outer
            iteration (round-robin over all axes across iterations)
            instead of all ``n`` axes every time, reusing the
            last-fitted ``(g_j, m_diag_j)`` for the rest. Cuts the
            dominant per-iteration cost from ``2*n`` objective
            evaluations to ``2*axes_per_iteration``, at the cost of
            acting on stale curvature/gradient estimates for the
            un-refreshed axes. Safe by construction: the trust-region's
            own accept/reject test (``rho``) still evaluates the true
            objective at the proposed step, so a step built from a stale
            model that has drifted just gets rejected and the radius
            shrinks, exactly as it would for a fresh but locally
            inaccurate model -- this does not bypass any correctness
            check, it only changes how often each axis's local model is
            refreshed. ``None`` (default) refits every axis every
            iteration, matching the original algorithm exactly.
            Ignored when ``harmonic_aware`` is set (that fit already
            costs materially more than the VQE-style 3-probe fit, so
            partial refresh is not exposed there in this pass).
        gp_surrogate: If ``True``, fit a running Gaussian-process
            surrogate (:class:`~.gp_surrogate.GPSurrogate`) on every
            trial-step evaluation spent so far (the initial center, the
            upfront warm-start batch -- see ``gp_warmstart_points`` --
            and every ``f(x + d)``, real or GP-predicted rejections
            excluded) and use it to predict the next trial-step value
            before spending a real evaluation on it. Axis-probe
            evaluations (the sinusoid-fit ``+-shift`` points) are kept
            out of this *spatial* fit: they are rays shot out one axis
            at a time from each iteration's center rather than a
            spatially representative sample, and were confirmed to
            induce a badly misleading covariance structure on
            anisotropic objectives if mixed in. They get their own,
            much more conservative reuse path instead -- see
            ``gp_axis_probe_max_dist`` below. The real trial-step
            evaluation is skipped **only when the GP is confident the
            step would be rejected** (its predictive confidence
            interval, ``gp_confidence_z`` standard deviations around the
            mean, lies entirely above the ``eta_low`` actual-reduction
            threshold, i.e. ``rho <= eta_low`` for every plausible true
            value). A rejected step never updates ``x`` or ``f_x`` --
            the trust region just shrinks -- so skipping it costs
            nothing to verify later; a real evaluation is always spent
            whenever the GP is not confidently predicting rejection
            (including every confident-accept case), so ``x``/``f_x``
            are never advanced on an unverified value and no
            re-evaluation safeguard is needed. This targets a different
            cost than ``axes_per_iteration``: the 1 trial-step
            evaluation per iteration, not the axis-fit probes, so the
            two are independent and can be combined. Never applies
            until at least ``gp_min_points`` evaluations have been
            recorded, and every iteration still performs the same
            accept/reject/radius-update logic -- only the source of a
            *rejected* ``f(x+d)`` (real vs. GP-predicted) ever changes.
            All distances used by the surrogate (its kernel, length
            scale, and the below pool/gate) are measured in the QFI
            metric ``F(x)`` at the current iterate, not raw Euclidean
            distance -- matching the trust region's own ellipsoidal
            geometry, and necessary on anisotropic landscapes where a
            Euclidean radius is a poor proxy for the objective's local
            variation scale. Defaults to ``False`` for backward
            compatibility.
        gp_noise: Assumed observation noise variance for the GP
            surrogate. Should reflect the objective's actual shot-noise
            level when known.
        gp_min_points: Minimum number of recorded evaluations before the
            GP surrogate will ever skip a real evaluation.
        gp_confidence_z: Number of predictive standard deviations
            required on the reject side of the ``eta_low`` threshold
            before a real evaluation is skipped. Larger values are more
            conservative (skip less often, trust the GP less).
        gp_pool_budget: Maximum number of points the GP surrogate
            retains. Once exceeded, only the ``gp_pool_budget`` points
            nearest the current iterate ``x`` (QFI metric) are kept --
            see :attr:`~.gp_surrogate.GPSurrogate.pool_budget`'s
            docstring for why distance-to-current-``x`` rather than
            insertion order.
        gp_warmstart_points: Number of extra real evaluations to spend
            upfront, before the main loop starts, spread across a few
            radii around ``x_initial`` (see
            :func:`~.gp_surrogate.warm_start_points`) -- gives the GP a
            genuine spatial sample to fit a length scale from before it
            is ever asked to predict anything, rather than relying on
            whatever sparse handful of trial-step points the trajectory
            happens to have produced by the time ``gp_min_points`` is
            first reached (confirmed to cause confidently-wrong early
            predictions without this). ``0`` (default) disables
            warm-starting; ignored when ``gp_surrogate`` is ``False``.
        gp_axis_probe_max_dist: If ``> 0`` (and ``gp_surrogate`` is
            ``True``), let axis probes attempt to reuse a previously
            recorded *real* probe of the same axis and sign, when one
            was recorded within this QFI-metric distance of the point
            about to be probed (see
            :meth:`~.gp_surrogate.GPSurrogate.axis_probe_lookup`) --
            this is an exact nearest-neighbor lookup against genuine
            evaluations, never a statistical/GP inference: an axis
            probe feeds directly into the *exact* per-axis sinusoid fit
            with no downstream accept/reject check to catch a wrong
            substitution, unlike the trial-step skip above, so anything
            less conservative than "a real value recorded very close
            by" was judged unsafe here. This base distance is further
            shrunk per-axis by that axis's current curvature estimate
            (``effective = gp_axis_probe_max_dist / sqrt(1 +
            |m_diag_j|)``) before being applied: a flat distance gate
            alone is not sufficient, since a tiny movement of the
            center changes the true gradient/curvature by a large
            amount on a stiff axis (confirmed by direct trace -- a flat
            gate reused stale probes on ~95% of queries on the
            stiffest axis of an ill-conditioned test, producing wrong
            final answers). ``0.0`` (default) disables this path
            entirely (every axis probe is a real evaluation, as in the
            original algorithm).
        stop_callback: Optional zero-argument callable checked at the
            top of every outer iteration; if it returns ``True``, the
            loop breaks immediately with ``converged=False`` rather
            than continuing on to ``maxfev``. Intended for a caller
            that wants to interrupt a single ``qfi_tr()`` call in
            response to state it tracks outside this function (e.g. a
            wrapped ``bb_func`` that flags a drift in some external
            signal) -- ``qfi_tr()`` itself has no notion of what the
            callback is watching. Checked once per iteration, not
            once per axis probe or GP-skip decision, so a ``True``
            takes effect at the granularity of a full outer step
            (typically ``n`` + a few evaluations late, not
            mid-axis-fit). ``None`` (default) disables this entirely,
            matching prior behavior exactly.
    """

    init_delta: float = 0.5
    max_delta: float = 2.0
    tol_delta: float = 1e-4
    eta_low: float = 0.25
    eta_high: float = 0.75
    shrink_factor: float = 0.5
    expand_factor: float = 2.0
    tol_norm_g: float = 1e-4
    maxfev: int = 50
    boundary_tol: float = 1e-2
    axis_shift: float = np.pi / 2
    check_axis_model: bool = False
    axis_model_residual_tol: float = 1e-6
    harmonic_aware: bool = False
    harmonic_min: int = 1
    harmonic_max: int = 24
    harmonic_convergence_tol: float = 1e-2
    max_workers: int | None = None
    axes_per_iteration: int | None = None
    gp_surrogate: bool = False
    gp_noise: float = 1e-6
    gp_min_points: int = 8
    gp_confidence_z: float = 3.0
    gp_pool_budget: int = 40
    gp_warmstart_points: int = 0
    gp_axis_probe_max_dist: float = 0.0
    stop_callback: Callable[[], bool] | None = None


@dataclass
class QFIResult:
    """Result of the QFI trust-region optimization.

    Attributes:
        x: Final parameter values.
        fun: Final objective value.
        iteration: Number of outer iterations performed.
        nfev: Number of objective evaluations.
        delta: Final trust-region radius.
        converged: Whether the algorithm converged (gradient or radius
            tolerance satisfied) rather than hitting ``maxfev``.
        history: Per-iteration snapshots (populated only if
            ``track_history=True``), each a dict with keys ``x``, ``f``,
            ``g``, ``delta``, ``d``, ``rho``.
        n_gp_skips: Number of trial-step evaluations skipped in favor of
            a GP surrogate prediction (``0`` if ``QFIParams.gp_surrogate``
            was not set). Each skip avoided one real objective
            evaluation that would otherwise have counted toward
            ``nfev``.
        n_axis_probe_reuses: Number of axis-probe evaluations skipped in
            favor of a previously recorded real probe of the same axis
            and sign (``0`` unless ``QFIParams.gp_axis_probe_max_dist >
            0``). Each reuse avoided one real objective evaluation that
            would otherwise have counted toward ``nfev``.
    """

    x: NDArray[np.float64]
    fun: float
    iteration: int
    nfev: int
    delta: float
    converged: bool
    history: list[dict] = field(default_factory=list)
    n_gp_skips: int = 0
    n_axis_probe_reuses: int = 0


class AxisModelMismatchError(RuntimeError):
    """Raised when the exact-sinusoid per-axis model does not fit the
    objective at one or more axes.

    This means at least one parameter enters the circuit through more
    than one native rotation gate, or through a gate whose generator
    does not have the eigenvalue spacing the model assumes (period
    exactly ``2*pi`` in the parameter) -- e.g. a QAOA mixer angle
    ``beta``, which enters through one ``RX(2*beta)`` per qubit and is a
    pure 4th-harmonic function of ``beta`` with zero 1st-harmonic
    content, or a QAOA cost angle ``gamma`` shared by several ``RZZ``
    gates, a pure 2nd harmonic. In both cases the symmetric 3-point
    probe alone cannot detect the mismatch: it silently returns
    ``D=0`` (zero gradient) at *every* point, which
    :func:`qfi_tr` would otherwise read as immediate convergence.
    """


def _make_axis_probe_func(
    bb_func: Callable[[NDArray[np.float64]], float],
    gp: GPSurrogate,
    axis: int,
    x_center: NDArray[np.float64],
    shift: float,
    qfi: NDArray[np.float64],
    max_dist: float,
    curvature_estimate: float = 0.0,
) -> tuple[Callable[[NDArray[np.float64]], float], list[int]]:
    """Wrap ``bb_func`` so ``fit_axis_model``'s two +-shift probes for
    ``axis`` first try :meth:`GPSurrogate.axis_probe_lookup`, falling back
    to (and recording) a real evaluation otherwise.

    ``fit_axis_model`` only ever calls this at ``x_center`` itself (never
    probed -- ``f_center`` is passed separately) and at ``x_center +/-
    shift*e_axis``, so the sign is recovered by comparing the queried
    point's ``axis`` coordinate to ``x_center``'s.

    ``max_dist`` is shrunk by this axis's own curvature estimate
    (``curvature_estimate``, typically ``|m_diag_j|`` from the last fit
    of this axis) before being handed to the lookup:
    ``effective_max_dist = max_dist / sqrt(1 + curvature_estimate)``. A
    flat QFI-metric distance gate alone is not safe here: on a stiff
    axis, a tiny movement of ``x_center`` changes the true local
    gradient/curvature by an amount proportional to that stiffness, so a
    query point that looks "close" in QFI metric can still correspond to
    a substantially different true axis model (confirmed by direct
    trace -- a 0.05 center shift on an axis with curvature ~1e4 changes
    the fitted gradient by ~1e3, while a flat ``max_dist=0.3`` gate
    reused it anyway on ~95% of probes). Scaling by curvature makes the
    gate tighter exactly where reuse is riskiest, and leaves it loose on
    genuinely flat axes where reuse is safe and most valuable. (A
    steeper linear ``1 + curvature`` falloff was tried and measured to
    give no consistent improvement over sqrt on ill-conditioned sweeps.)

    A curvature-scaled refresh cap (forcing a stiff axis back to a real
    evaluation sooner than :attr:`.GPSurrogate.axis_probe_refresh_every`'s
    flat default) was also tried, to close a residual precision gap seen
    on ill-conditioned sweeps (curvature ~50-100). It did close that gap,
    but a full sweep (several conditioning levels, 10 seeds each, generous
    ``maxfev`` so every run genuinely converges) showed it costs *more*
    total evaluations than the plain baseline on nearly a third of seeds
    tested (up to -180% on the worst case) -- forcing so many extra real
    refreshes on stiff axes that reuse stops paying for itself. Reverted
    in favor of the flat cap, which measured cleanly (consistent net
    savings, no regressions) at the moderate conditioning this algorithm
    is normally used at.

    Returns:
        ``(wrapped_func, n_reused)`` where ``n_reused`` is a 1-element
        list (mutable box) incremented each time a lookup hit avoided a
        real evaluation, so the caller can read it after
        ``fit_axis_model`` returns.
    """
    effective_max_dist = max_dist / np.sqrt(1.0 + abs(curvature_estimate))
    n_reused = [0]

    def probe_func(point: NDArray[np.float64]) -> float:
        sign = 1 if point[axis] >= x_center[axis] else -1
        cached = gp.axis_probe_lookup(axis, sign, point, qfi, effective_max_dist)
        if cached is not None:
            n_reused[0] += 1
            return cached
        value = float(bb_func(point))
        gp.record_axis_probe(axis, sign, point, value)
        return value

    return probe_func, n_reused


def _fit_gradient_and_diagonal_model(
    bb_func: Callable[[NDArray[np.float64]], float],
    x: NDArray[np.float64],
    n: int,
    shift: float,
    f_center: float,
    *,
    check_model: bool = False,
    residual_tol: float = 1e-6,
    harmonic_aware: bool = False,
    harmonic_min: int = 1,
    harmonic_max: int = 24,
    harmonic_convergence_tol: float = 1e-2,
    max_workers: int | None = None,
    axes_to_fit: NDArray[np.intp] | None = None,
    g_stale: NDArray[np.float64] | None = None,
    m_diag_stale: NDArray[np.float64] | None = None,
    gp: GPSurrogate | None = None,
    qfi: NDArray[np.float64] | None = None,
    gp_axis_probe_max_dist: float = 0.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64], int, int]:
    """Fit per-axis models and assemble ``g`` and diagonal ``M``.

    Uses the corrected sign convention ``M_jj = -B_j`` (see module
    docstring) rather than the paper reference code's ``abs(B_j)``.

    Args:
        check_model: If ``True``, verify each axis's fitted model against
            a fourth probe point (see :func:`fit_axis_model`'s
            ``check_residual``) and raise :class:`AxisModelMismatchError`
            if any axis's residual exceeds ``residual_tol``. Costs one
            extra objective evaluation per axis. Ignored when
            ``harmonic_aware`` is set (the model is fit correctly rather
            than merely checked, so no mismatch can occur).
        residual_tol: Absolute mismatch tolerance for the ``check_model``
            check.
        harmonic_aware: If ``True``, fit each axis with
            :func:`.axis_model.fit_axis_model_adaptive` instead of the
            fixed 3-probe :func:`fit_axis_model`.
        harmonic_min: Passed through to ``fit_axis_model_adaptive``.
        harmonic_max: Passed through to ``fit_axis_model_adaptive``.
        harmonic_convergence_tol: Passed through to
            ``fit_axis_model_adaptive``.
        max_workers: If set and ``harmonic_aware`` is ``True``, fit axes
            concurrently in a ``ThreadPoolExecutor`` of this size rather
            than sequentially. Each axis's fit is independent (no shared
            state read or written in this branch), so results are
            identical to the sequential loop, just computed in parallel.
            Ignored (sequential loop, exact prior behavior) when ``None``
            or when ``harmonic_aware`` is ``False`` -- the non-harmonic
            branch below mutates shared ``gp`` state per axis and is not
            parallelized by this option.
        axes_to_fit: If given, only refit these axis indices; every other
            axis reuses the corresponding entry of ``g_stale``/
            ``m_diag_stale`` instead of spending new evaluations on it.
            ``None`` (default) fits every axis, matching the original
            algorithm.
        g_stale: Previous iteration's gradient vector, required
            (and reused for un-refit axes) when ``axes_to_fit`` is given.
        m_diag_stale: Previous iteration's diagonal curvature model,
            required (and reused for un-refit axes) when ``axes_to_fit``
            is given.
        gp: If given (with ``harmonic_aware=False``), each axis's two
            +-shift probes first check
            :meth:`~.gp_surrogate.GPSurrogate.axis_probe_lookup` for a
            previously recorded *real* probe of that same axis and sign
            within an effective distance (QFI metric, and shrunk by
            that axis's current curvature estimate -- see
            ``gp_axis_probe_max_dist``) and reuse it in place of a fresh
            evaluation if found -- an exact nearest-neighbor lookup, not
            a GP inference, since an axis probe feeds an exact sinusoid
            fit with no downstream accept/reject check to catch a wrong
            substitution. Every probe actually evaluated (not reused) is
            recorded via :meth:`~.gp_surrogate.GPSurrogate.record_axis_probe`
            for future reuse.
        qfi: QFI matrix at ``x``, required (and only used) when ``gp`` is
            given, defining the metric ``gp_axis_probe_max_dist`` is
            measured in.
        gp_axis_probe_max_dist: Base maximum QFI-metric distance to a
            recorded same-axis-and-sign probe for reuse to be offered.
            Scaled down per-axis by that axis's last-fitted curvature
            magnitude (``effective = gp_axis_probe_max_dist / sqrt(1 +
            |m_diag_j|)``) before being passed to the lookup: on a stiff
            axis, a small movement of the center changes the true local
            gradient/curvature by a large amount, so a flat distance
            gate alone was confirmed to reuse badly stale probes almost
            every time (measured ~95% reuse rate on the stiffest axis of
            an ill-conditioned test case, producing wrong final
            answers); scaling by curvature tightens the gate exactly
            where reuse is riskiest and leaves it loose on flat axes
            where it is safe.

    Returns:
        Tuple of ``(g, m_diag, n_probe_evals, n_axis_probe_reuses)``
        where ``n_probe_evals`` is the number of real objective
        evaluations spent this call (less than the full ``2*n`` when
        ``axes_to_fit`` restricts the refit to a subset, or when ``gp``
        reuses some probes; varies further when ``harmonic_aware`` is
        set, since different axes may converge at different harmonic
        orders) and ``n_axis_probe_reuses`` is how many of the skipped
        evaluations came from an axis-probe cache hit specifically
        (always ``0`` unless ``gp`` is given).
    """
    indices: range | NDArray[np.intp] = range(n) if axes_to_fit is None else axes_to_fit
    g = np.zeros(n) if g_stale is None else g_stale.copy()
    m_diag = np.zeros(n) if m_diag_stale is None else m_diag_stale.copy()
    n_probe_evals = 0
    n_axis_probe_reuses = 0

    if harmonic_aware:
        index_list = list(indices)

        def fit_one(j: int):
            return fit_axis_model_adaptive(
                bb_func,
                x,
                j,
                min_harmonic=harmonic_min,
                max_harmonic=harmonic_max,
                convergence_tol=harmonic_convergence_tol,
            )

        if max_workers is not None and len(index_list) > 1:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                models = list(executor.map(fit_one, index_list))
        else:
            models = [fit_one(j) for j in index_list]

        for j, model in zip(index_list, models, strict=False):
            g[j] = model.gradient
            m_diag[j] = model.curvature
            n_probe_evals += 2 * model.harmonic + 1
        return g, m_diag, n_probe_evals, n_axis_probe_reuses

    bad_axes = []
    for j in indices:
        if gp is not None and qfi is not None:
            probe_func, n_reused = _make_axis_probe_func(
                bb_func,
                gp,
                j,
                x,
                shift,
                qfi,
                gp_axis_probe_max_dist,
                curvature_estimate=m_diag[j],
            )
        else:
            probe_func, n_reused = bb_func, [0]

        model = fit_axis_model(
            probe_func, x, j, shift=shift, f_center=f_center, check_residual=check_model
        )
        g[j] = model.D
        m_diag[j] = -model.B
        n_probe_evals += 2 + (1 if check_model else 0) - n_reused[0]
        n_axis_probe_reuses += n_reused[0]
        if check_model and model.residual is not None and model.residual > residual_tol:
            bad_axes.append((j, model.residual))

    if bad_axes:
        details = ", ".join(f"axis {j} (residual={r:.3g})" for j, r in bad_axes)
        raise AxisModelMismatchError(
            f"Exact-sinusoid per-axis model does not fit the objective at: {details}. "
            f"This optimizer requires every parameter to enter the circuit through "
            f"exactly one native rotation gate with unit eigenvalue spacing; QAOA-style "
            f"ansatze (shared mixer/cost angles across multiple gates) violate this. "
            f"See AxisModelMismatchError's docstring, or set QFIParams.harmonic_aware=True "
            f"to fit these axes correctly at a higher per-axis evaluation cost."
        )

    return g, m_diag, n_probe_evals, n_axis_probe_reuses


def solve_qfi_subproblem(
    g: NDArray[np.float64],
    m_diag: NDArray[np.float64],
    qfi: NDArray[np.float64],
    delta: float,
) -> tuple[NDArray[np.float64], float]:
    """Solve the QFI-ellipsoid trust-region subproblem.

    Minimizes ``g^T d + 0.5 * d^T M d`` subject to ``d^T F d <= delta^2``,
    where ``M = diag(m_diag)``.

    Degenerate (near-singular) ``F`` is handled by restricting the problem
    to the non-null subspace of ``F`` (eigenvalues above
    :data:`_NULLSPACE_TOL`) and zero-filling the null directions, since a
    null direction of the QFI metric corresponds to a parameter direction
    that does not change the quantum state at all.

    Args:
        g: Gradient vector (from the per-axis sine coefficients ``D_j``).
        m_diag: Diagonal of the local curvature model ``M`` (from
            ``-B_j``).
        qfi: Quantum Fisher Information matrix ``F`` at the current point.
        delta: Trust-region radius.

    Returns:
        Tuple of ``(d, predicted_reduction)`` where ``d`` is the step and
        ``predicted_reduction`` is ``-(g^T d + 0.5 * d^T M d)`` (the
        decrease in the local model).
    """
    n = len(g)
    m_mat = np.diag(m_diag)

    eigvals_f, eigvecs_f = np.linalg.eigh(qfi)
    mask = eigvals_f > _NULLSPACE_TOL

    if not np.any(mask):
        # Fully degenerate F: no direction changes the quantum state
        # locally, so no motion is well-posed under this metric.
        return np.zeros(n), 0.0

    q = eigvecs_f[:, mask]
    lam_f = eigvals_f[mask]
    k = len(lam_f)

    # Reduce to a Euclidean-ball subproblem via u = L^{1/2} Q^T d.
    l_sqrt = np.sqrt(lam_f)
    l_inv_sqrt = 1.0 / l_sqrt

    q_t = q.T
    g_tilde = l_inv_sqrt * (q_t @ g)
    m_tilde = (l_inv_sqrt[:, None] * (q_t @ m_mat @ q)) * l_inv_sqrt[None, :]
    m_tilde = 0.5 * (m_tilde + m_tilde.T)

    eigvals_m = np.linalg.eigvalsh(m_tilde)

    def _step_from_u(u: NDArray[np.float64]) -> NDArray[np.float64]:
        d_reduced = q @ (l_inv_sqrt * u)
        return cast(NDArray[np.float64], d_reduced)

    if np.all(eigvals_m > 0):
        u_newton = -np.linalg.solve(m_tilde, g_tilde)
        if np.linalg.norm(u_newton) <= delta:
            d = _step_from_u(u_newton)
            predicted_reduction = -(g @ d + 0.5 * d @ (m_mat @ d))
            return d, float(predicted_reduction)

    min_eig_m = float(np.min(eigvals_m)) if k > 0 else 0.0
    lam_lo = max(0.0, -min_eig_m + 1e-10)

    def secular(lam: float) -> float:
        shifted = m_tilde + lam * np.eye(k)
        u = -np.linalg.solve(shifted, g_tilde)
        return float(np.linalg.norm(u) - delta)

    lam_hi = lam_lo + 1.0
    max_doublings = 100
    doublings = 0
    while secular(lam_hi) > 0 and doublings < max_doublings:
        lam_hi *= 2.0
        doublings += 1

    if secular(lam_lo) <= 0:
        lam_star = lam_lo
    else:
        lam_star = brentq(secular, lam_lo, lam_hi, xtol=1e-12, rtol=1e-12)

    u_star = -np.linalg.solve(m_tilde + lam_star * np.eye(k), g_tilde)
    d = _step_from_u(u_star)
    predicted_reduction = -(g @ d + 0.5 * d @ (m_mat @ d))
    return d, float(predicted_reduction)


def qfi_tr(
    bb_func: Callable[[NDArray[np.float64]], float],
    x_initial: NDArray[np.float64],
    qfi_func: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    params: QFIParams | None = None,
    *,
    track_history: bool = False,
    seed: int | None = None,
) -> QFIResult:
    """Run the QFI-shaped trust-region optimization loop.

    Args:
        bb_func: Objective function ``f(x) -> float``.
        x_initial: Initial parameter values.
        qfi_func: Callable returning the Quantum Fisher Information matrix
            ``F(x)`` at a given point.
        params: Algorithm parameters. Defaults to :class:`QFIParams`.
        track_history: If ``True``, records per-iteration snapshots in the
            returned result's ``history``.
        seed: Seed for the random generator used by
            ``QFIParams.gp_warmstart_points`` (the upfront warm-start
            batch's sample directions). Only relevant when that is set;
            ignored otherwise. ``None`` (default) uses fresh entropy.

    Returns:
        A :class:`QFIResult`.
    """
    p = params or QFIParams()
    n = len(x_initial)

    gp: GPSurrogate | None = None
    if p.gp_surrogate:
        gp = GPSurrogate(noise=p.gp_noise, min_points=p.gp_min_points, pool_budget=p.gp_pool_budget)

    def recorded_bb_func(point: NDArray[np.float64]) -> float:
        # Only ever called on the initial center, the upfront warm-start
        # batch, and trial-step points (never axis probes -- those go
        # through their own separate exact-lookup cache, see
        # _make_axis_probe_func / GPSurrogate.record_axis_probe), so
        # every point recorded here is a genuine spatial sample of f,
        # not a one-axis ray from some iteration's center.
        value = float(bb_func(point))
        if gp is not None:
            gp.add(point, value)
        return value

    x = np.array(x_initial, dtype=np.float64, copy=True)
    delta = p.init_delta
    nfev = 0

    f_x = recorded_bb_func(x)
    nfev += 1

    if gp is not None and p.gp_warmstart_points > 0:
        rng = np.random.default_rng(seed)
        qfi_0 = np.asarray(qfi_func(x), dtype=np.float64)
        for wp in warm_start_points(x, qfi_0, delta, p.gp_warmstart_points, rng):
            recorded_bb_func(wp)
            nfev += 1

    history: list[dict] = []
    converged = False
    iteration = 0
    n_gp_skips = 0
    n_axis_probe_reuses = 0

    partial_refresh = (
        p.axes_per_iteration is not None and not p.harmonic_aware and 0 < p.axes_per_iteration < n
    )
    cursor = 0
    g_prev: NDArray[np.float64] | None = None
    m_diag_prev: NDArray[np.float64] | None = None

    for iteration in range(1, p.maxfev + 1):
        if p.stop_callback is not None and p.stop_callback():
            converged = False
            iteration -= 1
            break

        check_model = p.check_axis_model and iteration == 1 and not p.harmonic_aware

        if partial_refresh and iteration > 1:
            # Round-robin: every axis gets refreshed at least once every
            # ceil(n / axes_per_iteration) iterations; un-refreshed axes
            # reuse last iteration's fitted (g_j, m_diag_j).
            # partial_refresh is only True when axes_per_iteration is set.
            assert p.axes_per_iteration is not None
            k = p.axes_per_iteration
            axes_to_fit = (cursor + np.arange(k)) % n
            cursor = (cursor + k) % n
        else:
            axes_to_fit = None

        # Computed here (rather than after the axis fit, as in the
        # original ordering) because the axis-probe-reuse mechanism
        # (gp_axis_probe_max_dist below) needs a QFI matrix already in
        # hand to measure distance-to-a-recorded-probe by; it's the same
        # F(x) that solve_qfi_subproblem/gp.prune below would compute
        # anyway, just moved earlier -- no semantic change to its use
        # elsewhere in the loop.
        #
        # When harmonic_aware and max_workers are both set, qfi_func(x) is
        # run on a background thread overlapping the axis fit below: the
        # harmonic_aware branch of _fit_gradient_and_diagonal_model never
        # reads qfi (only the non-harmonic GP axis-probe path does), so
        # the two calls have no data dependency on each other within this
        # iteration -- qfi is only consumed afterwards, by gp.prune/
        # solve_qfi_subproblem.
        qfi_executor = None
        qfi_future = None
        qfi_executor = None
        qfi = None
        if p.harmonic_aware and p.max_workers is not None:
            # Submitted but not awaited yet -- overlaps with the axis fit
            # below, which the harmonic_aware branch never blocks on qfi
            # for. Awaited (qfi_future.result()) only after that call
            # returns.
            qfi_executor = ThreadPoolExecutor(max_workers=1)
            qfi_future = qfi_executor.submit(qfi_func, x)
        else:
            qfi = np.asarray(qfi_func(x), dtype=np.float64)

        g, m_diag, n_probe_evals, n_reused_this_iter = _fit_gradient_and_diagonal_model(
            bb_func,
            x,
            n,
            p.axis_shift,
            f_x,
            check_model=check_model,
            residual_tol=p.axis_model_residual_tol,
            harmonic_aware=p.harmonic_aware,
            harmonic_min=p.harmonic_min,
            harmonic_max=p.harmonic_max,
            harmonic_convergence_tol=p.harmonic_convergence_tol,
            max_workers=p.max_workers,
            axes_to_fit=axes_to_fit,
            g_stale=g_prev,
            m_diag_stale=m_diag_prev,
            gp=gp,
            qfi=qfi,
            gp_axis_probe_max_dist=p.gp_axis_probe_max_dist,
        )
        if qfi_future is not None:
            qfi = np.asarray(qfi_future.result(), dtype=np.float64)
            # qfi_executor is set alongside qfi_future in the same branch.
            assert qfi_executor is not None
            qfi_executor.shutdown()
        # qfi is now set: either directly in the else branch above, or from
        # the future just awaited.
        assert qfi is not None
        nfev += n_probe_evals
        n_axis_probe_reuses += n_reused_this_iter
        g_prev, m_diag_prev = g, m_diag

        if np.linalg.norm(g) < p.tol_norm_g:
            converged = True
            iteration -= 1
            break

        if gp is not None:
            # Re-center the retained point pool on the current iterate
            # before using it to predict anything -- see
            # GPSurrogate.prune's docstring for why distance-to-current-x
            # (in the QFI metric F(x) computed above) rather than plain
            # insertion order.
            gp.prune(x, qfi)

        d, predicted_reduction = solve_qfi_subproblem(g, m_diag, qfi, delta)

        x_trial = x + d
        f_new = None

        if gp is not None and predicted_reduction > 0:
            # rho > eta_low  <=>  f_new < f_x - eta_low*predicted_reduction
            # A rejected step never advances x/f_x -- the trust region
            # just shrinks -- so this is the only direction a GP skip
            # can be free to verify later: skip the real evaluation only
            # when the GP's confidence interval at x_trial lies entirely
            # ABOVE this threshold, i.e. the step would be rejected
            # regardless of where in that interval the true value falls.
            # A confident-accept skip is deliberately not offered: it
            # would advance x/f_x on an unverified value, which would
            # then need paying back via a forced real re-check before
            # the next axis fit trusts it as f_center -- and since
            # accepted steps are the common case in practice, that
            # payback cancels most of the savings (confirmed by an
            # earlier smoke test: identical nfev with vs without the GP
            # despite skips being reported). Confident rejection carries
            # no such cost.
            thresh_low = f_x - p.eta_low * predicted_reduction
            gp_mean, gp_std = gp.predict(x_trial, qfi, max_dist=delta)
            if np.isfinite(gp_std):
                margin = p.gp_confidence_z * gp_std
                if gp_mean - margin > thresh_low:
                    f_new = gp_mean
                    n_gp_skips += 1

        if f_new is None:
            f_new = recorded_bb_func(x_trial)
            nfev += 1

        actual_reduction = f_x - f_new
        if predicted_reduction > 0:
            rho = actual_reduction / predicted_reduction
        else:
            rho = -np.inf

        d_norm_f = float(np.sqrt(max(float(d @ (qfi @ d)), 0.0)))
        hit_boundary = d_norm_f >= (1.0 - p.boundary_tol) * delta

        if rho > p.eta_low:
            x_new = x_trial
            f_x_new = f_new
            accepted = True
        else:
            x_new = x
            f_x_new = f_x
            accepted = False

        if rho > p.eta_high and hit_boundary:
            delta = min(delta * p.expand_factor, p.max_delta)
        elif rho < p.eta_low:
            delta = delta * p.shrink_factor

        if track_history:
            history.append(
                {
                    "x": x.copy(),
                    "f": f_x,
                    "g": g.copy(),
                    "delta": delta,
                    "d": d.copy(),
                    "rho": rho,
                }
            )

        x = x_new
        f_x = f_x_new

        if not accepted and delta < p.tol_delta:
            converged = True
            break

    return QFIResult(
        x=x,
        fun=f_x,
        iteration=iteration,
        nfev=nfev,
        delta=delta,
        converged=converged,
        history=history,
        n_gp_skips=n_gp_skips,
        n_axis_probe_reuses=n_axis_probe_reuses,
    )
