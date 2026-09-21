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

"""Trust-region optimizer co-designed for HGLE."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray

from .optimizers.qfi.gp_surrogate import GPSurrogate, warm_start_points


@dataclass
class TrustRegionConfig:
    """Configuration for HGLE trust-region optimizer.

    Attributes:
        initial_radius: Initial trust-region radius Δ₀.
        max_radius: Maximum trust-region radius Δ_max.
        min_radius: Minimum trust-region radius (convergence threshold).
        eta_accept: Minimum ρ to accept a step (typically 0.1).
        eta_good: ρ threshold for expanding trust region (typically 0.75).
        max_iterations: Maximum number of iterations.
        gradient_tol: Convergence tolerance on gradient norm.
        gp_surrogate: If ``True``, maintain a :class:`.GPSurrogate` over
            every real objective evaluation and use it to skip a probe
            evaluation when the surrogate is confident enough that the
            skip cannot change the resulting quadratic model's fit
            outcome (see :meth:`HGLETrustRegion._probe_value`). Since
            this optimizer has no Quantum Fisher Information matrix
            (unlike :class:`~qiskit_addon_hgle.qfi_trust_region.QFITrustRegion`),
            distances are measured in plain Euclidean space -- the
            surrogate is given an identity metric, under which its
            QFI-metric machinery degenerates exactly to Euclidean
            distance. Opt-in and off by default; only useful when
            objective evaluations are expensive relative to the extra
            bookkeeping.
        gp_noise: Assumed i.i.d. observation noise variance for the GP
            surrogate. Only used when ``gp_surrogate`` is ``True``.
        gp_min_points: Minimum accumulated points before the GP
            surrogate will offer a non-trivial prediction. Only used
            when ``gp_surrogate`` is ``True``.
        gp_pool_budget: Maximum number of points the GP surrogate
            retains before pruning to the nearest ``gp_pool_budget``
            points around the current center. Only used when
            ``gp_surrogate`` is ``True``.
        gp_warmstart_points: Number of extra points to sample around
            ``x0`` and evaluate upfront to seed the GP surrogate before
            the main loop starts. Only used when ``gp_surrogate`` is
            ``True``.
        gp_confidence_z: Number of standard deviations the GP's
            predictive interval must clear the probe-skip threshold by
            before a probe evaluation is skipped. Only used when
            ``gp_surrogate`` is ``True``.
    """

    initial_radius: float = 0.5
    max_radius: float = 2.0
    min_radius: float = 1e-4
    eta_accept: float = 0.1
    eta_good: float = 0.75
    max_iterations: int = 50
    gradient_tol: float = 1e-4
    gp_surrogate: bool = False
    gp_noise: float = 1e-6
    gp_min_points: int = 8
    gp_pool_budget: int = 40
    gp_warmstart_points: int = 0
    gp_confidence_z: float = 2.0


@dataclass
class TrustRegionResult:
    """Result from trust-region optimization.

    Attributes:
        optimal_params: Best parameters found.
        optimal_value: Best objective value found.
        n_iterations: Number of iterations performed.
        converged: Whether convergence criteria were met.
        param_history: History of parameter values.
        value_history: History of objective values.
        radius_history: History of trust-region radii.
    """

    optimal_params: NDArray[np.float64]
    optimal_value: float
    n_iterations: int
    converged: bool
    param_history: list[NDArray[np.float64]] | None = None
    value_history: list[float] | None = None
    radius_history: list[float] | None = None


class HGLETrustRegion:
    """Trust-region optimizer co-designed for HGLE.

    Uses probe-based quadratic model fitting, optimized for the
    smooth landscape that HGLE compression creates.

    The algorithm:
    1. Generate probes around current point
    2. Fit quadratic model to probe values
    3. Solve trust-region subproblem
    4. Accept/reject step based on actual vs predicted reduction
    5. Adjust trust region radius accordingly

    Args:
        objective: Objective function to minimize.
        n_params: Number of parameters.
        config: Trust-region configuration.

    Example:
        >>> tr = HGLETrustRegion(hgle_sampler, n_params=4)
        >>> result = tr.minimize(x0)
        >>> print(f"Optimal value: {result.optimal_value:.4f}")
    """

    def __init__(
        self,
        objective: Callable[[NDArray], float],
        n_params: int,
        config: TrustRegionConfig | None = None,
    ):
        self.objective = objective
        self.n_params = n_params
        self.config = config or TrustRegionConfig()
        self._identity_metric = np.eye(n_params)
        self.n_gp_skips = 0

    def _record(self, gp: GPSurrogate | None, x: NDArray[np.float64], f: float) -> None:
        if gp is not None:
            gp.add(x, f)

    def _probe_value(
        self, gp: GPSurrogate | None, point: NDArray[np.float64], radius: float
    ) -> float:
        """Evaluate the objective at ``point``, or reuse a confident GP prediction.

        Each probe contributes one row to the quadratic model's
        least-squares fit, so (unlike a trial step) there is no direct
        accept/reject check downstream of any single probe to catch a
        wrong substitution -- only the final step's own ρ-test, several
        probes and one least-squares solve later. A skip is therefore
        only offered when the surrogate's predictive interval is tight
        relative to the trust region itself: a probe whose true value
        could plausibly differ from the GP mean by more than a small
        fraction of the radius could shift the fitted gradient/Hessian
        enough to change the resulting step, so it is not treated as a
        safe substitution.
        """
        if gp is not None and gp.n_points >= self.config.gp_min_points:
            mean, std = gp.predict(point, self._identity_metric, max_dist=radius)
            if np.isfinite(std) and self.config.gp_confidence_z * std < 0.1 * radius:
                self.n_gp_skips += 1
                return mean
        value = float(self.objective(point))
        self._record(gp, point, value)
        return value

    def minimize(
        self,
        x0: NDArray[np.float64],
        *,
        track_history: bool = False,
    ) -> TrustRegionResult:
        """Run trust-region optimization.

        Args:
            x0: Initial parameter values.
            track_history: Whether to track parameter/value history.

        Returns:
            TrustRegionResult with optimal parameters and convergence info.
        """
        params = x0.copy()
        value = self.objective(params)
        radius = self.config.initial_radius

        gp: GPSurrogate | None = None
        if self.config.gp_surrogate:
            gp = GPSurrogate(
                noise=self.config.gp_noise,
                min_points=self.config.gp_min_points,
                pool_budget=self.config.gp_pool_budget,
            )
        self._record(gp, params, value)

        if gp is not None and self.config.gp_warmstart_points > 0:
            rng = np.random.default_rng()
            for wp in warm_start_points(
                params, self._identity_metric, radius, self.config.gp_warmstart_points, rng
            ):
                self._record(gp, wp, float(self.objective(wp)))

        converged = False
        iteration = 0

        param_history = [params.copy()] if track_history else None
        value_history = [value] if track_history else None
        radius_history = [radius] if track_history else None

        for _iteration in range(self.config.max_iterations):
            probes = self._generate_probes(radius)

            values = [value]
            for probe in probes[1:]:
                values.append(self._probe_value(gp, params + probe, radius))

            g, H = self._fit_quadratic(probes, values)

            if np.linalg.norm(g) < self.config.gradient_tol:
                converged = True
                break

            step = self._solve_subproblem(g, H, radius)
            candidate_point = params + step

            candidate_value = float(self.objective(candidate_point))
            self._record(gp, candidate_point, candidate_value)

            pred_reduction = -(np.dot(g, step) + 0.5 * np.dot(step, H @ step))
            actual_reduction = value - candidate_value

            if pred_reduction > 1e-10:
                rho = actual_reduction / pred_reduction
            else:
                rho = 0.0

            if rho > self.config.eta_accept:
                params = candidate_point
                value = candidate_value
                if rho > self.config.eta_good:
                    radius = min(2 * radius, self.config.max_radius)
            else:
                radius = max(radius / 2, self.config.min_radius)

            if gp is not None:
                gp.prune(params, self._identity_metric)

            if track_history:
                # These three are initialized to lists (not None) exactly
                # when track_history is set, above.
                assert param_history is not None
                assert value_history is not None
                assert radius_history is not None
                param_history.append(params.copy())
                value_history.append(value)
                radius_history.append(radius)

            if radius <= self.config.min_radius:
                break

        return TrustRegionResult(
            optimal_params=params,
            optimal_value=value,
            n_iterations=iteration + 1,
            converged=converged,
            param_history=param_history,
            value_history=value_history,
            radius_history=radius_history,
        )

    def _generate_probes(self, radius: float) -> list[NDArray]:
        """Generate probe directions for quadratic model fitting.

        Generates 2n+1 probes: center point and ±radius along each axis.

        Args:
            radius: Current trust-region radius.

        Returns:
            List of probe offsets from current point.
        """
        probes: list[NDArray] = [np.zeros(self.n_params)]
        for i in range(self.n_params):
            e_i = np.zeros(self.n_params)
            e_i[i] = radius
            probes.append(e_i)
            probes.append(-e_i)
        return probes

    def _fit_quadratic(self, probes: list[NDArray], values: list[float]) -> tuple[NDArray, NDArray]:
        """Fit quadratic model to probe values.

        Fits f(x) ≈ f(0) + g'x + (1/2)x'Hx using least squares.

        Args:
            probes: List of probe offsets.
            values: Objective values at each probe.

        Returns:
            Tuple of (gradient, Hessian approximation).
        """
        dim = self.n_params
        n_probes = len(probes)
        n_coeffs = 1 + dim + dim * (dim + 1) // 2

        X = np.zeros((n_probes, n_coeffs))
        X[:, 0] = 1

        for i, delta in enumerate(probes):
            X[i, 1 : dim + 1] = delta
            idx = dim + 1
            for j in range(dim):
                for k in range(j, dim):
                    if j == k:
                        X[i, idx] = 0.5 * delta[j] * delta[k]
                    else:
                        X[i, idx] = delta[j] * delta[k]
                    idx += 1

        coeffs, _, _, _ = np.linalg.lstsq(X, values, rcond=None)

        g = coeffs[1 : dim + 1]
        H = np.zeros((dim, dim))
        idx = dim + 1
        for j in range(dim):
            for k in range(j, dim):
                H[j, k] = H[k, j] = coeffs[idx]
                idx += 1

        return g, H

    def _solve_subproblem(self, g: NDArray, H: NDArray, radius: float) -> NDArray:
        """Solve trust-region subproblem.

        Minimizes g'δ + (1/2)δ'Hδ subject to ||δ|| ≤ radius.

        Uses the dogleg method: try Newton step, fall back to
        Cauchy point (scaled gradient) if Newton step is too large.

        Args:
            g: Gradient estimate.
            H: Hessian estimate.
            radius: Current trust-region radius.

        Returns:
            Step direction δ.
        """
        try:
            delta = -np.linalg.solve(H, g)
            if np.linalg.norm(delta) <= radius:
                return delta
        except np.linalg.LinAlgError:
            pass

        gHg = np.dot(g, H @ g)
        g_norm = np.linalg.norm(g)

        if g_norm < 1e-10:
            return np.zeros(self.n_params)

        if gHg <= 0:
            return cast(NDArray, -radius * g / g_norm)

        tau = min(1.0, g_norm**3 / (radius * gHg))
        return cast(NDArray, -tau * radius * g / g_norm)
