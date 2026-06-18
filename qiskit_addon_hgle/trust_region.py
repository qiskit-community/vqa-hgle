"""Trust-region optimizer co-designed for HGLE."""

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import NDArray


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
    """

    initial_radius: float = 0.5
    max_radius: float = 2.0
    min_radius: float = 1e-4
    eta_accept: float = 0.1
    eta_good: float = 0.75
    max_iterations: int = 50
    gradient_tol: float = 1e-4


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

        converged = False
        iteration = 0

        param_history = [params.copy()] if track_history else None
        value_history = [value] if track_history else None
        radius_history = [radius] if track_history else None

        for iteration in range(self.config.max_iterations):
            probes = self._generate_probes(radius)

            values = [value]
            for probe in probes[1:]:
                values.append(self.objective(params + probe))

            g, H = self._fit_quadratic(probes, values)

            if np.linalg.norm(g) < self.config.gradient_tol:
                converged = True
                break

            step = self._solve_subproblem(g, H, radius)

            candidate_value = self.objective(params + step)

            pred_reduction = -(np.dot(g, step) + 0.5 * np.dot(step, H @ step))
            actual_reduction = value - candidate_value

            if pred_reduction > 1e-10:
                rho = actual_reduction / pred_reduction
            else:
                rho = 0.0

            if rho > self.config.eta_accept:
                params = params + step
                value = candidate_value
                if rho > self.config.eta_good:
                    radius = min(2 * radius, self.config.max_radius)
            else:
                radius = max(radius / 2, self.config.min_radius)

            if track_history:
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
        probes = [np.zeros(self.n_params)]
        for i in range(self.n_params):
            e_i = np.zeros(self.n_params)
            e_i[i] = radius
            probes.append(e_i)
            probes.append(-e_i)
        return probes

    def _fit_quadratic(
        self, probes: list[NDArray], values: list[float]
    ) -> tuple[NDArray, NDArray]:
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
            return -radius * g / g_norm

        tau = min(1.0, g_norm**3 / (radius * gHg))
        return -tau * radius * g / g_norm
