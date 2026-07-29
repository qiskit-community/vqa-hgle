"""CRVG-based optimizer for HGLE.

This module provides a wrapper around the vendored/ported CRVG algorithm
that matches the interface of HGLETrustRegion and DFOTrustRegion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from .optimizers.crvg import CRVGParams, crvg_tr
from .trust_region import TrustRegionResult

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from scipy.optimize import OptimizeResult


@dataclass
class CRVGConfig:
    """Configuration for the CRVG optimizer.

    This matches the CRVG algorithm parameters with names more consistent
    with HGLETrustRegion's TrustRegionConfig.

    Attributes:
        learning_rate: Step size applied to the recursive gradient estimate.
        epsilon: Finite-difference step size for the directional-derivative
            corrections computed along Hadamard probe directions.
        clip_value: Element-wise clipping bound applied to every gradient
            estimate (snapshot and recursive corrections alike).
        max_iterations: Maximum number of objective evaluations.
        func_tol: Stop early if the best value fails to improve by more than
            this amount for ``patience`` consecutive epochs.
        patience: Number of consecutive non-improving epochs required before
            declaring convergence. A single non-improving epoch is expected
            even mid-optimization against a noisy objective (e.g. HGLE's
            sampled energy estimator), so this guards against stopping too
            early.
        snapshot_gradient_method: Method passed to ``objective.gradient(...)``
            for the once-per-epoch full-gradient snapshot, when the objective
            exposes a ``.gradient`` method (as
            :class:`~qiskit_addon_hgle.HGLESampler` and
            :class:`~qiskit_addon_hgle.AdaptiveHGLE` do). One of
            "param-shift", "central", "forward". Ignored (falls back to a
            central finite difference computed from the objective alone) if
            the objective has no ``.gradient`` method.
    """

    learning_rate: float = 0.05
    epsilon: float = 0.05
    clip_value: float = 2.0
    max_iterations: int = 1000
    func_tol: float = 1e-12
    patience: int = 5
    snapshot_gradient_method: str = "param-shift"

    def to_crvg_params(self) -> CRVGParams:
        """Convert to CRVGParams for the underlying algorithm."""
        return CRVGParams(
            learning_rate=self.learning_rate,
            epsilon=self.epsilon,
            clip_value=self.clip_value,
            maxfev=self.max_iterations,
            tol_f=self.func_tol,
            patience=self.patience,
        )


class CRVGTrustRegion:
    """CRVG-based optimizer for HGLE.

    Uses a SPIDER/STORM-style recursive variance-reduced gradient estimator
    with structured Hadamard probing directions:

    1. Every epoch, compute a full gradient snapshot at the current point
       (via ``objective.gradient(...)`` when available, else a central
       finite difference).
    2. Take one step using that exact snapshot.
    3. For the remaining ``n_params - 1`` inner steps, correct the running
       gradient estimate cheaply using a single-direction directional
       derivative probed at both the old and new points, instead of
       recomputing a full gradient.

    This trades exact per-step gradients for a much cheaper recursive
    estimate (3 objective evaluations per inner step, vs. a full gradient),
    at the cost of accumulating drift between snapshots. It is intended as
    a lower-overhead alternative to :class:`~qiskit_addon_hgle.HGLETrustRegion`
    and :class:`~qiskit_addon_hgle.DFOTrustRegion` on smooth, HGLE-compressed
    landscapes.

    Args:
        objective: Objective function to minimize. If it exposes a
            ``.gradient(params, method=...)`` method, that is used for the
            per-epoch snapshot gradient; otherwise a central finite
            difference is computed from ``objective`` calls alone.
        n_params: Number of parameters.
        config: CRVG configuration.

    Example:
        >>> crvg = CRVGTrustRegion(hgle_sampler, n_params=4)
        >>> result = crvg.minimize(x0)
        >>> print(f"Optimal value: {result.optimal_value:.4f}")

    Reference:
        C. Fang, C.J. Li, Z. Lin, and T. Zhang. SPIDER: Near-Optimal
        Non-Convex Optimization via Stochastic Path-Integrated Differential
        Estimator. NeurIPS, 2018.
    """

    def __init__(
        self,
        objective: Callable[[NDArray], float],
        n_params: int,
        config: CRVGConfig | None = None,
    ):
        self.objective = objective
        self.n_params = n_params
        self.config = config or CRVGConfig()

    def _make_grad_func(self) -> Callable[[NDArray], NDArray] | None:
        """Build a full-gradient callable from ``objective.gradient``, if present."""
        gradient_fn = getattr(self.objective, "gradient", None)
        if not callable(gradient_fn):
            return None

        method = self.config.snapshot_gradient_method

        def grad_func(theta: NDArray[np.float64]) -> NDArray[np.float64]:
            try:
                return np.asarray(gradient_fn(theta, method=method), dtype=np.float64)
            except TypeError:
                return np.asarray(gradient_fn(theta), dtype=np.float64)

        return grad_func

    def minimize(
        self,
        x0: NDArray[np.float64],
        *,
        track_history: bool = False,
    ) -> TrustRegionResult:
        """Run CRVG optimization.

        Args:
            x0: Initial parameter values.
            track_history: Whether to track parameter/value history.

        Returns:
            TrustRegionResult with optimal parameters and convergence info.
            ``radius_history`` is populated with the (constant) learning rate
            at each recorded step, for interface parity with the other
            trust-region optimizers.
        """
        params = self.config.to_crvg_params()
        grad_func = self._make_grad_func()

        result = crvg_tr(
            bb_func=self.objective,
            x_initial=x0,
            grad_func=grad_func,
            params=params,
            track_history=track_history,
        )

        param_history = None
        value_history = None
        radius_history = None

        if track_history and result.history:
            param_history = [h["x"] for h in result.history]
            value_history = [h["f"] for h in result.history]
            radius_history = [self.config.learning_rate] * len(result.history)

        return TrustRegionResult(
            optimal_params=result.x,
            optimal_value=result.fun,
            n_iterations=result.nfev,
            converged=result.converged,
            param_history=param_history,
            value_history=value_history,
            radius_history=radius_history,
        )


def crvg_minimize(
    fun: Callable[..., float],
    x0: NDArray[np.float64],
    args: tuple = (),
    jac: Callable[..., NDArray[np.float64]] | bool | None = None,
    **options: Any,
) -> OptimizeResult:
    """CRVG optimizer exposed via the scipy custom-minimizer protocol.

    This allows CRVG to be used directly as a ``method`` for
    :func:`scipy.optimize.minimize`::

        from scipy.optimize import minimize
        from qiskit_addon_hgle import crvg_minimize

        result = minimize(cost_fn, x0, method=crvg_minimize)

    Args:
        fun: Objective function ``f(x, *args) -> float``.
        x0: Initial parameter values.
        args: Extra positional arguments passed to ``fun`` (and ``jac``).
        jac: Optional gradient function ``jac(x, *args) -> NDArray``, used as
            the once-per-epoch full-gradient snapshot. If ``jac`` is
            ``True``, ``fun`` is assumed to return ``(value, gradient)`` and
            is used for both roles. If ``None`` or ``False``, CRVG falls
            back to an internal central finite difference.
        **options: CRVG options. Recognized keys match
            :class:`CRVGConfig` fields: ``learning_rate``, ``epsilon``,
            ``clip_value``, ``max_iterations`` (also accepts scipy's
            conventional ``maxiter``/``maxfev``), ``func_tol``.

    Returns:
        A scipy ``OptimizeResult`` with ``x``, ``fun``, ``nit``, ``nfev``,
        and ``success`` fields.
    """
    from scipy.optimize import OptimizeResult

    config = CRVGConfig(
        learning_rate=options.get("learning_rate", CRVGConfig.learning_rate),
        epsilon=options.get("epsilon", CRVGConfig.epsilon),
        clip_value=options.get("clip_value", CRVGConfig.clip_value),
        max_iterations=options.get(
            "max_iterations", options.get("maxiter", options.get("maxfev", CRVGConfig.max_iterations))
        ),
        func_tol=options.get("func_tol", CRVGConfig.func_tol),
    )
    params = config.to_crvg_params()

    if args:

        def bb_func(x: NDArray[np.float64]) -> float:
            return fun(x, *args)

    else:
        bb_func = fun

    grad_func = None
    if callable(jac):
        if args:

            def grad_func(x: NDArray[np.float64]) -> NDArray[np.float64]:
                return np.asarray(jac(x, *args), dtype=np.float64)

        else:

            def grad_func(x: NDArray[np.float64]) -> NDArray[np.float64]:
                return np.asarray(jac(x), dtype=np.float64)

    result = crvg_tr(
        bb_func=bb_func,
        x_initial=np.asarray(x0, dtype=np.float64),
        grad_func=grad_func,
        params=params,
        track_history=False,
    )

    return OptimizeResult(
        x=result.x,
        fun=result.fun,
        nit=result.nit,
        nfev=result.nfev,
        success=True,
        status=0 if result.converged else 1,
        message="Optimization terminated successfully."
        if result.converged
        else "Maximum number of function evaluations reached.",
    )
