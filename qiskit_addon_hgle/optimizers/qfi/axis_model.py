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

"""Exact per-axis sinusoid model fit for QFI trust-region optimization.

For an ansatz where each parameter enters through exactly one native
Pauli-rotation gate, the cost function restricted to a single axis
(holding all other parameters fixed) is an exact sinusoid:

    C_j(theta_j) = A_j + B_j * cos(theta_j) + D_j * sin(theta_j)

This module fits (A_j, B_j, D_j) exactly from 3 objective evaluations per
axis, at shifts 0, +shift, -shift (Rotosolve-style). No least-squares or
interpolation is needed since the model class matches the true function
exactly.

For axes that violate that assumption (a parameter shared across several
native gates -- e.g. QAOA's mixer/cost angles -- has higher-harmonic
content, not just a 1st-harmonic sinusoid), :func:`fit_axis_model_adaptive`
generalizes to a truncated Fourier series fit at a harmonic order ``H`` that
is grown until the fitted gradient stops changing, using trigonometric
interpolation (an exact fit of ``2*H+1`` equally-spaced probes, not a
least-squares approximation) so the result is exact once ``H`` reaches the
true bandwidth rather than merely an improving approximation. See that
function's docstring for why a truncated *least-squares* fit at a fixed
small ``H`` is unsound (aliasing), not just imprecise.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass
class AxisModel:
    """Exact single-axis sinusoid model ``A + B*cos(theta) + D*sin(theta)``.

    The model is expressed relative to the current axis value: ``theta``
    here means the *offset* from the point at which the model was fit, so
    ``C(0) = A + B`` recovers the center value and the axis gradient at
    the center is ``D`` (since ``dC/dtheta|_0 = -B*sin(0) + D*cos(0) = D``).

    Attributes:
        A: Offset coefficient.
        B: Cosine coefficient.
        D: Sine coefficient.
        residual: Absolute mismatch between the fitted model and a fourth,
            independent probe evaluation (see :func:`fit_axis_model`'s
            ``check_residual``). ``None`` if the check was not requested.
            A large residual means the true single-axis dependence is not
            a period-``2*pi`` sinusoid -- e.g. a parameter that enters
            through more than one native rotation gate, or through a gate
            whose generator has eigenvalue spacing other than 1 (giving a
            higher-harmonic dependence such as QAOA's mixer angle, which
            is exactly period-``pi/2`` and has zero fundamental-harmonic
            content) -- so ``D`` (and hence the fitted gradient) cannot be
            trusted at this point.
    """

    A: float
    B: float
    D: float
    residual: float | None = None


def fit_axis_model(
    bb_func: Callable[[NDArray[np.float64]], float],
    x: NDArray[np.float64],
    axis: int,
    shift: float = np.pi / 2,
    f_center: float | None = None,
    *,
    check_residual: bool = False,
) -> AxisModel:
    """Fit the exact sinusoid model for one parameter axis.

    Evaluates ``bb_func`` at ``x``, ``x + shift*e_axis``, and
    ``x - shift*e_axis``, then solves the resulting 3x3 linear system in
    closed form (exact for ``shift = pi/2``; a general shift is solved via
    the closed-form coefficients that reduce to the same three-point fit
    for any ``shift`` with ``sin(shift) != 0``).

    Args:
        bb_func: Objective function ``f(x) -> float``.
        x: Point at which to fit the model (all axes at their current
            values).
        axis: Index of the parameter axis to fit.
        shift: Shift magnitude used for the two probe evaluations.
            Defaults to ``pi/2``, which gives the simple closed-form
            coefficients of Rotosolve/parameter-shift.
        f_center: Value of ``bb_func(x)`` if already known, to avoid a
            redundant evaluation (mirrors ``HGLETrustRegion``'s reuse of
            the cached center value).
        check_residual: If ``True``, spend one extra evaluation at a
            fourth, non-symmetric offset (``shift / 3``) and record how
            far the fitted 3-point sinusoid model misses that point in
            :attr:`AxisModel.residual`. This is the only way to detect
            that a parameter violates the "exactly one native rotation
            gate" assumption the model class requires: such a violation
            can leave ``D`` (and hence the fitted gradient) *exactly*
            zero rather than merely inaccurate -- e.g. QAOA's mixer angle
            enters through one ``RX(2*beta)`` per qubit and is an exact
            *4th*-harmonic function of beta with zero 1st-harmonic
            content, so the symmetric 3-point probe alone cannot reveal
            the mismatch (``c_plus == c_minus`` exactly at every point).

    Returns:
        The fitted :class:`AxisModel` for this axis.
    """
    c0 = f_center if f_center is not None else float(bb_func(x))

    x_plus = np.array(x, dtype=np.float64, copy=True)
    x_plus[axis] += shift
    c_plus = float(bb_func(x_plus))

    x_minus = np.array(x, dtype=np.float64, copy=True)
    x_minus[axis] -= shift
    c_minus = float(bb_func(x_minus))

    if np.isclose(shift, np.pi / 2):
        # cos(shift) = 0, sin(shift) = 1: the exact three-point closed form.
        B = c0 - 0.5 * (c_plus + c_minus)
        D = 0.5 * (c_plus - c_minus)
        A = 0.5 * (c_plus + c_minus)
    else:
        cos_s = np.cos(shift)
        sin_s = np.sin(shift)
        if abs(sin_s) < 1e-12:
            raise ValueError(f"shift={shift} gives sin(shift)=0; cannot solve for D")
        # c0 = A + B
        # c_plus  = A + B*cos_s + D*sin_s
        # c_minus = A + B*cos_s - D*sin_s
        # => c_plus + c_minus = 2*A + 2*B*cos_s
        #    c_plus + c_minus - 2*cos_s*c0 = 2*A + 2*B*cos_s - 2*cos_s*(A+B)
        #                                  = 2*A*(1 - cos_s)
        D = (c_plus - c_minus) / (2.0 * sin_s)
        A = (c_plus + c_minus - 2.0 * cos_s * c0) / (2.0 * (1.0 - cos_s))
        B = c0 - A

    residual = None
    if check_residual:
        probe_shift = shift / 3.0
        x_probe = np.array(x, dtype=np.float64, copy=True)
        x_probe[axis] += probe_shift
        c_probe = float(bb_func(x_probe))
        c_model = A + B * np.cos(probe_shift) + D * np.sin(probe_shift)
        residual = abs(c_probe - c_model)

    return AxisModel(A=A, B=B, D=D, residual=residual)


@dataclass
class HarmonicAxisModel:
    """Truncated Fourier-series model for one axis, fit at harmonic order H.

    Generalizes :class:`AxisModel` to
    ``C(theta) = a0 + sum_{k=1}^{H} (a_k*cos(k*theta) + b_k*sin(k*theta))``.
    The axis gradient at the fit center is ``sum_k k*b_k`` (differentiate
    term-by-term and evaluate at ``theta=0``).

    Attributes:
        a: Cosine coefficients, ``a[0]`` is the constant term, ``a[k]``
            for ``k=1..H``.
        b: Sine coefficients, ``b[0]`` is unused (kept for index parity
            with ``a``), ``b[k]`` for ``k=1..H``.
        harmonic: The harmonic order ``H`` this model was fit at.
        gradient: ``sum_{k=1}^{H} k*b[k]``, the axis gradient at the
            center.
        curvature: ``-sum_{k=1}^{H} k^2*a[k]``, the negative second
            derivative at the center (``d^2C/dtheta^2|_0 = -sum_k k^2*a_k``),
            using the same sign convention as :class:`AxisModel`'s
            ``M_jj = -B_j`` so the two models plug into
            :func:`.qfi_tr.solve_qfi_subproblem` identically.
    """

    a: NDArray[np.float64]
    b: NDArray[np.float64]
    harmonic: int
    gradient: float
    curvature: float


def fit_axis_model_harmonic(
    bb_func: Callable[[NDArray[np.float64]], float],
    x: NDArray[np.float64],
    axis: int,
    harmonic: int,
) -> HarmonicAxisModel:
    """Fit an exact truncated Fourier model of order ``harmonic`` for one axis.

    Samples ``2*harmonic + 1`` equally-spaced points around the axis value
    (trigonometric interpolation) and solves the resulting square linear
    system exactly -- this is *not* a least-squares approximation: if the
    true single-axis function has no harmonic content above ``harmonic``,
    the fit is exact to floating-point precision. If it does have content
    above ``harmonic``, that content aliases onto the fitted low-order
    coefficients (see :func:`fit_axis_model_adaptive`'s docstring), so this
    function alone does not tell you whether ``harmonic`` was high enough --
    callers that don't already know the true bandwidth should use
    :func:`fit_axis_model_adaptive` instead.

    Args:
        bb_func: Objective function ``f(x) -> float``.
        x: Point at which to fit the model.
        axis: Index of the parameter axis to fit.
        harmonic: Truncation order ``H``. Uses ``2*H+1`` probe evaluations.

    Returns:
        The fitted :class:`HarmonicAxisModel`.
    """
    n_probes = 2 * harmonic + 1
    offsets = 2.0 * np.pi * np.arange(n_probes) / n_probes

    values = np.empty(n_probes)
    for i, off in enumerate(offsets):
        x_probe = np.array(x, dtype=np.float64, copy=True)
        x_probe[axis] += off
        values[i] = float(bb_func(x_probe))

    # Trigonometric interpolation via a real DFT: for n_probes = 2H+1 samples
    # over one full period, the DFT directly gives the exact Fourier
    # coefficients of the (unique) degree-H trigonometric interpolant.
    coeffs = np.fft.rfft(values) / n_probes
    a = np.zeros(harmonic + 1)
    b = np.zeros(harmonic + 1)
    a[0] = coeffs[0].real
    for k in range(1, harmonic + 1):
        a[k] = 2.0 * coeffs[k].real
        b[k] = -2.0 * coeffs[k].imag

    ks = np.arange(1, harmonic + 1)
    gradient = float(np.sum(ks * b[1:]))
    curvature = float(-np.sum(ks**2 * a[1:]))
    return HarmonicAxisModel(a=a, b=b, harmonic=harmonic, gradient=gradient, curvature=curvature)


def fit_axis_model_adaptive(
    bb_func: Callable[[NDArray[np.float64]], float],
    x: NDArray[np.float64],
    axis: int,
    *,
    min_harmonic: int = 1,
    max_harmonic: int = 24,
    convergence_tol: float = 1e-2,
) -> HarmonicAxisModel:
    """Fit a per-axis Fourier model, growing the harmonic order until the
    gradient estimate converges.

    Background: :func:`fit_axis_model` assumes every parameter enters the
    circuit through exactly one native rotation gate (pure 1st-harmonic
    dependence). QAOA-style ansatze violate this -- e.g. the mixer angle
    enters via ``RX(2*beta)`` per qubit (pure 4th harmonic) and a shared
    cost angle across multiple ``RZZ`` gates produces a mixture of even
    harmonics whose maximum order grows with the qubit's degree and circuit
    depth (empirically observed up to order 12-16 on realistic instances,
    with no clean closed-form bound on it, so it must be discovered rather
    than assumed).

    A single fixed-``H`` truncated fit is not merely imprecise here -- it
    can be actively wrong. Sampling at only ``2H+1`` points aliases any true
    harmonic content above ``H`` onto the fitted low-order coefficients
    (this is a direct consequence of the sampling theorem, not a numerical
    artifact), and the resulting gradient estimate can flip sign
    non-monotonically as ``H`` increases rather than converging smoothly.
    This function instead doubles ``H`` starting from ``min_harmonic`` and
    stops as soon as the *fitted gradient itself* stops changing by more
    than ``convergence_tol`` (relative to its own magnitude) between
    successive doublings -- at that point the fit is either exact (H has
    reached or passed the true bandwidth) or as good as this budget allows.

    This trades cost for correctness: each doubling costs ``2H+1`` objective
    evaluations. For axes with high true bandwidth this is expensive (tens
    to ~50 evaluations per axis per outer iteration) relative to a 3-probe
    VQE-style fit or a typical COBYLA step -- see the ``check_axis_model``
    discussion in :mod:`.qfi_tr` for when this cost is and is not worth
    paying.

    Args:
        bb_func: Objective function ``f(x) -> float``.
        x: Point at which to fit the model.
        axis: Index of the parameter axis to fit.
        min_harmonic: Starting harmonic order.
        max_harmonic: Hard cap on the harmonic order, to bound worst-case
            cost. If reached without convergence, returns the fit at this
            order (a documented best-effort result, not an error).
        convergence_tol: Relative-change tolerance on the gradient estimate
            between successive doublings of ``H`` that signals convergence.

    Returns:
        The :class:`HarmonicAxisModel` at the harmonic order where the fit
        converged (or at ``max_harmonic`` if it never did).
    """
    h = max(1, min_harmonic)
    model = fit_axis_model_harmonic(bb_func, x, axis, h)

    while h < max_harmonic:
        h_next = min(h * 2, max_harmonic)
        next_model = fit_axis_model_harmonic(bb_func, x, axis, h_next)

        denom = max(abs(model.gradient), abs(next_model.gradient), 1e-12)
        relative_change = abs(next_model.gradient - model.gradient) / denom

        model = next_model
        h = h_next
        if relative_change < convergence_tol:
            break

    return model
