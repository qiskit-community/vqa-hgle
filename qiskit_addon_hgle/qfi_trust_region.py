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

"""QFI-shaped trust-region optimizer for HGLE.

This module provides a wrapper around the QFI trust-region algorithm
(:mod:`qiskit_addon_hgle.optimizers.qfi`) that matches the interface of
:class:`~qiskit_addon_hgle.HGLETrustRegion` and
:class:`~qiskit_addon_hgle.DFOTrustRegion`.

Unlike the other trust-region optimizers, this method needs the ansatz
circuit itself (and something that can run it) to estimate the Quantum
Fisher Information matrix -- it cannot treat the objective as a bare
scalar black box.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .optimizers.qfi import AxisModelMismatchError as AxisModelMismatchError
from .optimizers.qfi import QFIParams, qfi_tr
from .qfi import qfi_lincomb_qgt, qfi_manual_overlap
from .trust_region import TrustRegionResult

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from qiskit.circuit import QuantumCircuit
    from qiskit.primitives import BaseEstimatorV2, BaseSamplerV2

# The manual-overlap QFI estimator costs O(n^2) circuit evaluations per
# iteration; beyond this threshold, lincomb_qgt is strongly preferred --
# it uses ReverseQGT (quadratic in gate/parameter count via statevector
# manipulation, not circuit evaluations) for ansatz.num_qubits <= 22, and
# falls back to genuinely parameter-shift-based LinCombQGT above that.
HIGH_DIM_THRESHOLD = 50


@dataclass
class QFIConfig:
    """Configuration for the QFI trust-region optimizer.

    Field names mirror :class:`~qiskit_addon_hgle.TrustRegionConfig` and
    :class:`~qiskit_addon_hgle.DFOConfig` where the concepts coincide.

    Attributes:
        initial_radius: Initial trust-region radius, measured in the QFI
            metric (``d^T F d <= Delta^2``).
        max_radius: Maximum trust-region radius.
        min_radius: Minimum trust-region radius; optimization stops once
            the radius shrinks below this after a rejected step.
        eta_accept: Ratio threshold above which a step is accepted.
        eta_good: Ratio threshold above which the radius expands
            (provided the step also reached the ellipsoid boundary).
        shrink_factor: Multiplicative radius shrink factor.
        expand_factor: Multiplicative radius expand factor.
        gradient_tol: Stop if the per-axis gradient norm falls below this.
        max_iterations: Maximum number of outer iterations.
        boundary_tol: Relative tolerance for deciding whether a step
            reached the ellipsoid boundary.
        axis_shift: Shift used for the per-axis sinusoid model probes.
            ``pi/2`` is exact for any parameter that enters through
            exactly one native Pauli-rotation gate.
        qfi_method: Which QFI estimator to use: ``"lincomb_qgt"``
            (default; uses ``ReverseQGT`` for ``ansatz.num_qubits <= 22``,
            falling back to Qiskit's parameter-shift-based ``LinCombQGT``
            above that) or ``"manual_overlap"`` (finite-difference-of-
            fidelity fallback, O(n^2) circuit evaluations).
        check_axis_model: If ``True``, verify on the first iteration that
            the exact-sinusoid per-axis model assumption actually holds
            (one extra objective evaluation per parameter) and raise
            ``AxisModelMismatchError`` instead of silently reporting
            spurious convergence. This assumption fails for any
            parameter that enters the circuit through more than one
            native rotation gate -- e.g. a QAOA mixer angle shared
            across qubits, or a cost angle shared across edges -- where
            the fitted gradient is identically zero by construction.
            Defaults to ``False`` for backward compatibility; strongly
            recommended when the ansatz is not known to satisfy the
            "exactly one native Pauli-rotation gate per parameter"
            assumption (VQE-style ansatze typically do; QAOA does not).
        axis_model_residual_tol: Absolute mismatch tolerance for the
            ``check_axis_model`` check.
        harmonic_aware: If ``True``, replace the fixed 3-probe per-axis
            sinusoid fit with an adaptive truncated Fourier-series fit
            (:func:`~qiskit_addon_hgle.optimizers.qfi.axis_model.fit_axis_model_adaptive`)
            that grows the fitted harmonic order per axis until the
            gradient estimate converges, rather than merely detecting
            that the 1st-harmonic assumption fails. This makes the
            optimizer *usable* on QAOA-style ansatze (shared mixer/cost
            angles across multiple native gates), not just able to
            detect that it can't be used, at a real per-axis cost that
            scales with that axis's true harmonic bandwidth (up to
            ``2*harmonic_max+1`` objective evaluations per axis per
            outer iteration, versus 3 for the VQE-style model) -- this
            can be one to two orders of magnitude more circuit
            evaluations per iteration than COBYLA on realistic QAOA
            instances, so it is a correctness-over-speed choice, not a
            free upgrade. When set, ``check_axis_model`` has no effect
            (the model is fit correctly rather than merely checked).
            Defaults to ``False`` for backward compatibility.
        harmonic_min: Starting harmonic order for ``harmonic_aware`` fits.
        harmonic_max: Hard cap on the harmonic order for ``harmonic_aware``
            fits, bounding worst-case per-axis cost.
        harmonic_convergence_tol: Relative-change tolerance on the
            gradient estimate between successive harmonic-order doublings
            that signals convergence, for ``harmonic_aware`` fits.
        axes_per_iteration: If set, refit only this many axes per outer
            iteration (round-robin over all axes across iterations)
            instead of all ``n_params`` axes every time, reusing each
            un-refreshed axis's last-fitted gradient/curvature. Cuts the
            dominant per-iteration cost from ``2*n_params`` objective
            evaluations to ``2*axes_per_iteration`` -- e.g.
            ``axes_per_iteration=n_params // 3`` cuts that cost roughly
            3x. This is safe by construction: the trust-region's own
            accept/reject test still evaluates the true objective at
            every proposed step, so a step built from a stale model that
            has drifted is simply rejected and the radius shrinks, the
            same as it would for a fresh but locally inaccurate model --
            it can cost more outer iterations to converge (since each
            step is based on a less complete local picture), so the net
            evaluation savings depends on the problem; only the
            per-iteration cost is guaranteed to drop. ``None`` (default)
            refits every axis every iteration, matching the original
            algorithm exactly. Ignored when ``harmonic_aware`` is set.
        gp_surrogate: If ``True``, fit a running Gaussian-process
            surrogate on every objective evaluation spent so far and use
            it to predict the trial-step value before spending a real
            evaluation, skipping the real evaluation only when the GP is
            confident of the accept/reject outcome (see
            :class:`~qiskit_addon_hgle.optimizers.qfi.QFIParams`'s
            ``gp_surrogate`` for the exact decision rule). Targets the 1
            trial-step evaluation per iteration -- a different, and
            independent, cost from ``axes_per_iteration``'s axis-probe
            cost, so the two can be combined. Every iteration still runs
            the same accept/reject/radius-update logic; only the source
            of the trial-step value (real vs. GP-predicted) changes, and
            the final reported value is always a real evaluation.
            Defaults to ``False`` for backward compatibility.
        gp_noise: Assumed observation noise variance for the GP
            surrogate; should reflect the objective's actual shot-noise
            level when known.
        gp_min_points: Minimum number of recorded evaluations before the
            GP surrogate will ever skip a real evaluation.
        gp_confidence_z: Number of predictive standard deviations
            required on the correct side of each decision threshold
            before a real evaluation is skipped.
        gp_pool_budget: Maximum number of points the GP surrogate
            retains, kept as the ``gp_pool_budget`` points nearest the
            current iterate (QFI metric) once exceeded.
        gp_warmstart_points: Number of extra real evaluations to spend
            upfront, spread across a few radii around ``x0``, so the GP
            has a genuine spatial sample to fit before it is ever asked
            to predict anything. ``0`` (default) disables warm-starting.
        gp_axis_probe_max_dist: If ``> 0``, let axis probes reuse a
            previously recorded real probe of the same axis and sign
            when one lies within this QFI-metric distance -- an exact
            nearest-neighbor lookup, not a statistical prediction (see
            :class:`~qiskit_addon_hgle.optimizers.qfi.QFIParams`'s
            field of the same name for why this is deliberately more
            conservative than ``gp_surrogate``'s trial-step skip).
            ``0.0`` (default) disables this path.
        gp_seed: Seed for the random generator used by
            ``gp_warmstart_points``'s sample directions. ``None``
            (default) uses fresh entropy.
        stop_callback: Optional zero-argument callable checked at the
            top of every outer iteration; a ``True`` return breaks the
            loop immediately with ``converged=False`` instead of
            continuing to ``max_iterations``. See
            :class:`~qiskit_addon_hgle.optimizers.qfi.QFIParams`'s
            field of the same name for exact timing/granularity.
            ``None`` (default) disables this entirely.
        max_workers: If set, fit independent per-axis models (and, when
            ``harmonic_aware`` is set, the QFI estimate) concurrently
            using a thread pool of this size instead of sequentially.
            See :class:`~qiskit_addon_hgle.optimizers.qfi.QFIParams`'s
            field of the same name for the exact concurrency scope and
            safety argument. ``None`` (default) preserves the original
            sequential behavior exactly.
    """

    initial_radius: float = 0.5
    max_radius: float = 2.0
    min_radius: float = 1e-4
    eta_accept: float = 0.25
    eta_good: float = 0.75
    shrink_factor: float = 0.5
    expand_factor: float = 2.0
    gradient_tol: float = 1e-4
    max_iterations: int = 50
    boundary_tol: float = 1e-2
    axis_shift: float = np.pi / 2
    qfi_method: str = "lincomb_qgt"
    check_axis_model: bool = False
    axis_model_residual_tol: float = 1e-6
    harmonic_aware: bool = False
    harmonic_min: int = 1
    harmonic_max: int = 24
    harmonic_convergence_tol: float = 1e-2
    axes_per_iteration: int | None = None
    gp_surrogate: bool = False
    gp_noise: float = 1e-6
    gp_min_points: int = 8
    gp_confidence_z: float = 3.0
    gp_pool_budget: int = 40
    gp_warmstart_points: int = 0
    gp_axis_probe_max_dist: float = 0.0
    gp_seed: int | None = None
    stop_callback: Callable[[], bool] | None = None
    max_workers: int | None = None

    def to_qfi_params(self) -> QFIParams:
        """Convert to QFIParams for the underlying algorithm."""
        return QFIParams(
            init_delta=self.initial_radius,
            max_delta=self.max_radius,
            tol_delta=self.min_radius,
            eta_low=self.eta_accept,
            eta_high=self.eta_good,
            shrink_factor=self.shrink_factor,
            expand_factor=self.expand_factor,
            tol_norm_g=self.gradient_tol,
            maxfev=self.max_iterations,
            boundary_tol=self.boundary_tol,
            axis_shift=self.axis_shift,
            check_axis_model=self.check_axis_model,
            axis_model_residual_tol=self.axis_model_residual_tol,
            harmonic_aware=self.harmonic_aware,
            harmonic_min=self.harmonic_min,
            harmonic_max=self.harmonic_max,
            harmonic_convergence_tol=self.harmonic_convergence_tol,
            axes_per_iteration=self.axes_per_iteration,
            gp_surrogate=self.gp_surrogate,
            gp_noise=self.gp_noise,
            gp_min_points=self.gp_min_points,
            gp_confidence_z=self.gp_confidence_z,
            gp_pool_budget=self.gp_pool_budget,
            gp_warmstart_points=self.gp_warmstart_points,
            gp_axis_probe_max_dist=self.gp_axis_probe_max_dist,
            stop_callback=self.stop_callback,
            max_workers=self.max_workers,
        )


class QFITrustRegion:
    """QFI-shaped trust-region optimizer for HGLE.

    Builds a per-axis exact sinusoid model of the objective (3 circuit
    evaluations per parameter per iteration, Rotosolve-style) and shapes
    the trust-region constraint as an ellipsoid using the Quantum Fisher
    Information matrix ``F(theta)``, rather than a Euclidean ball. This
    can take larger, better-conditioned steps than a Euclidean
    trust-region method when the cost landscape's natural geometry
    (as seen by the quantum state) differs substantially from the
    parameter-space Euclidean metric.

    Requires the ansatz circuit itself. If ``objective`` is a
    :class:`~qiskit_addon_hgle.HGLESampler` instance, its ansatz and
    sampler are used automatically; otherwise pass ``ansatz`` (and,
    for ``qfi_method="manual_overlap"``, optionally ``sampler``)
    explicitly.

    By default, QFI estimation runs on exact (dense statevector)
    simulation regardless of what backend the objective itself uses,
    which caps usable circuit size well below what an efficiently
    simulable (e.g. low-entanglement) or hardware-backed objective could
    otherwise handle. ``sampler`` (used by ``qfi_method="manual_overlap"``)
    lets that estimator run on a different backend instead -- e.g. an Aer
    ``matrix_product_state`` sampler for large, low-entanglement ansatze.
    ``estimator`` (used by ``qfi_method="lincomb_qgt"``) only has this
    effect for ``ansatz.num_qubits > 22``: below that threshold,
    ``lincomb_qgt`` always uses ``ReverseQGT``'s exact statevector
    computation and ignores ``estimator`` entirely.

    Args:
        objective: Objective function to minimize, ``f(params) ->
            float``.
        n_params: Number of parameters.
        config: QFI configuration.
        ansatz: Parameterized circuit whose Fisher information shapes the
            trust region. Auto-detected from ``objective._ansatz`` if
            ``objective`` is an :class:`~qiskit_addon_hgle.HGLESampler`.
        sampler: Sampler primitive backing ``qfi_method="manual_overlap"``'s
            compute-uncompute fidelity measurements. ``None`` (default)
            estimates fidelity exactly via
            :class:`~qiskit.quantum_info.Statevector`. Auto-detected from
            ``objective._sampler`` if available -- note that an
            auto-detected :class:`~qiskit_addon_hgle.HGLESampler` sampler
            is a genuine :class:`~qiskit.primitives.BaseSamplerV2`
            backend and will be used for QFI estimation too, so pass
            ``sampler=None`` explicitly to keep exact QFI estimation
            alongside an approximate objective backend if that split is
            wanted instead.
        estimator: Estimator primitive backing ``qfi_method="lincomb_qgt"``.
            Only used for ``ansatz.num_qubits > 22``; below that,
            ``lincomb_qgt`` uses ``ReverseQGT`` and ignores this argument.
            ``None`` (default) estimates exactly via
            :class:`~qiskit.primitives.StatevectorEstimator`.

    Raises:
        ValueError: If no ansatz can be resolved from either the
            constructor arguments or the objective.

    Example:
        >>> qfi_opt = QFITrustRegion(hgle_sampler, n_params=4)
        >>> result = qfi_opt.minimize(x0)
        >>> print(f"Optimal value: {result.optimal_value:.4f}")

    Reference:
        ``qfi_trust_region_vqa`` (companion paper): the Quantum Fisher
        Information trust-region method for variational quantum
        algorithms.
    """

    def __init__(
        self,
        objective: Callable[[NDArray], float],
        n_params: int,
        config: QFIConfig | None = None,
        *,
        ansatz: QuantumCircuit | None = None,
        sampler: BaseSamplerV2 | None = None,
        estimator: BaseEstimatorV2 | None = None,
    ):
        self.objective = objective
        self.n_params = n_params
        self.config = config or QFIConfig()

        resolved_ansatz = ansatz if ansatz is not None else getattr(objective, "_ansatz", None)
        resolved_sampler = sampler if sampler is not None else getattr(objective, "_sampler", None)

        if resolved_ansatz is None:
            raise ValueError(
                "QFITrustRegion requires an ansatz circuit to estimate the Quantum "
                "Fisher Information matrix. Pass ansatz=... explicitly, or use an "
                "objective (such as HGLESampler) that exposes an '_ansatz' attribute."
            )

        self.ansatz = resolved_ansatz
        self.sampler = resolved_sampler
        self.estimator = estimator

        if self.config.qfi_method not in ("lincomb_qgt", "manual_overlap"):
            raise ValueError(
                f"Unknown qfi_method: {self.config.qfi_method!r}. "
                f"Expected 'lincomb_qgt' or 'manual_overlap'."
            )

        if self.config.qfi_method == "manual_overlap" and n_params > HIGH_DIM_THRESHOLD:
            warnings.warn(
                f"qfi_method='manual_overlap' costs O(n^2) circuit evaluations per "
                f"QFI estimate. With n_params={n_params}, consider qfi_method="
                f"'lincomb_qgt' instead.",
                UserWarning,
                stacklevel=2,
            )

    def _qfi_func(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.config.qfi_method == "manual_overlap":
            return qfi_manual_overlap(self.ansatz, x, sampler=self.sampler)
        return qfi_lincomb_qgt(self.ansatz, x, estimator=self.estimator)

    def minimize(
        self,
        x0: NDArray[np.float64],
        *,
        track_history: bool = False,
    ) -> TrustRegionResult:
        """Run QFI trust-region optimization.

        Args:
            x0: Initial parameter values.
            track_history: Whether to track parameter/value history.

        Returns:
            TrustRegionResult with optimal parameters and convergence
            info.
        """
        params = self.config.to_qfi_params()

        result = qfi_tr(
            bb_func=self.objective,
            x_initial=np.asarray(x0, dtype=np.float64),
            qfi_func=self._qfi_func,
            params=params,
            track_history=track_history,
            seed=self.config.gp_seed,
        )

        param_history = None
        value_history = None
        radius_history = None

        if track_history and result.history:
            param_history = [h["x"] for h in result.history]
            value_history = [h["f"] for h in result.history]
            radius_history = [h["delta"] for h in result.history]

            param_history.append(result.x.copy())
            value_history.append(result.fun)
            radius_history.append(result.delta)

        return TrustRegionResult(
            optimal_params=result.x,
            optimal_value=result.fun,
            n_iterations=result.iteration,
            converged=result.converged,
            param_history=param_history,
            value_history=value_history,
            radius_history=radius_history,
        )
