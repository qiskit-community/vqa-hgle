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
convention already used by ``dfo_tr`` and ``crvg_tr``).

Note on a known pitfall in the paper's own reference code: naively building
``M = diag(abs(B_j))`` silently flips the curvature sign whenever
``B_j > 0`` (a locally dome-shaped axis), routing the interior Newton step
down a descent direction of the *wrong* local model. This implementation
uses the honest sign convention ``M_jj = -B_j`` and checks positivity
directly rather than via ``abs()``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

from .axis_model import fit_axis_model, fit_axis_model_adaptive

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
    axes_per_iteration: int | None = None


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
    """

    x: NDArray[np.float64]
    fun: float
    iteration: int
    nfev: int
    delta: float
    converged: bool
    history: list[dict] = field(default_factory=list)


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
    axes_to_fit: NDArray[np.intp] | None = None,
    g_stale: NDArray[np.float64] | None = None,
    m_diag_stale: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], int]:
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

    Returns:
        Tuple of ``(g, m_diag, n_probe_evals)`` where ``n_probe_evals`` is
        the number of objective evaluations spent this call (less than
        the full ``2*n`` when ``axes_to_fit`` restricts the refit to a
        subset; varies further when ``harmonic_aware`` is set, since
        different axes may converge at different harmonic orders).
    """
    indices = range(n) if axes_to_fit is None else axes_to_fit
    g = np.zeros(n) if g_stale is None else g_stale.copy()
    m_diag = np.zeros(n) if m_diag_stale is None else m_diag_stale.copy()
    n_probe_evals = 0

    if harmonic_aware:
        for j in indices:
            model = fit_axis_model_adaptive(
                bb_func,
                x,
                j,
                min_harmonic=harmonic_min,
                max_harmonic=harmonic_max,
                convergence_tol=harmonic_convergence_tol,
            )
            g[j] = model.gradient
            m_diag[j] = model.curvature
            n_probe_evals += 2 * model.harmonic + 1
        return g, m_diag, n_probe_evals

    bad_axes = []
    for j in indices:
        model = fit_axis_model(
            bb_func, x, j, shift=shift, f_center=f_center, check_residual=check_model
        )
        g[j] = model.D
        m_diag[j] = -model.B
        n_probe_evals += 2 + (1 if check_model else 0)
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

    return g, m_diag, n_probe_evals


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
        return d_reduced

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

    Returns:
        A :class:`QFIResult`.
    """
    p = params or QFIParams()
    n = len(x_initial)

    x = np.array(x_initial, dtype=np.float64, copy=True)
    delta = p.init_delta
    nfev = 0

    f_x = float(bb_func(x))
    nfev += 1

    history: list[dict] = []
    converged = False
    iteration = 0

    partial_refresh = (
        p.axes_per_iteration is not None
        and not p.harmonic_aware
        and 0 < p.axes_per_iteration < n
    )
    all_axes = np.arange(n)
    cursor = 0
    g_prev: NDArray[np.float64] | None = None
    m_diag_prev: NDArray[np.float64] | None = None

    for iteration in range(1, p.maxfev + 1):
        check_model = p.check_axis_model and iteration == 1 and not p.harmonic_aware

        if partial_refresh and iteration > 1:
            # Round-robin: every axis gets refreshed at least once every
            # ceil(n / axes_per_iteration) iterations; un-refreshed axes
            # reuse last iteration's fitted (g_j, m_diag_j).
            k = p.axes_per_iteration
            axes_to_fit = (cursor + np.arange(k)) % n
            cursor = (cursor + k) % n
        else:
            axes_to_fit = None

        g, m_diag, n_probe_evals = _fit_gradient_and_diagonal_model(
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
            axes_to_fit=axes_to_fit,
            g_stale=g_prev,
            m_diag_stale=m_diag_prev,
        )
        nfev += n_probe_evals
        g_prev, m_diag_prev = g, m_diag

        if np.linalg.norm(g) < p.tol_norm_g:
            converged = True
            iteration -= 1
            break

        qfi = np.asarray(qfi_func(x), dtype=np.float64)

        d, predicted_reduction = solve_qfi_subproblem(g, m_diag, qfi, delta)

        f_new = float(bb_func(x + d))
        nfev += 1

        actual_reduction = f_x - f_new
        if predicted_reduction > 0:
            rho = actual_reduction / predicted_reduction
        else:
            rho = -np.inf

        d_norm_f = float(np.sqrt(max(d @ (qfi @ d), 0.0)))
        hit_boundary = d_norm_f >= (1.0 - p.boundary_tol) * delta

        if rho > p.eta_low:
            x_new = x + d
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
    )
