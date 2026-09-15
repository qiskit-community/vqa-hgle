"""HGLE algorithm implementing MinimumEigensolver interface."""

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Callable, Any

import numpy as np
from numpy.typing import NDArray
from qiskit.circuit import QuantumCircuit
from qiskit.primitives import BaseSamplerV2
from qiskit.quantum_info import SparsePauliOp
from qiskit_algorithms.optimizers import SPSA

from .adaptive import AdaptiveConfig, AdaptiveHGLE
from .crvg_trust_region import CRVGConfig, CRVGTrustRegion
from .diagnostics import HESDiagnostics
from .qfi_trust_region import QFIConfig, QFITrustRegion
from .sampler import HGLEConfig, HGLESampler
from .trust_region import HGLETrustRegion, TrustRegionConfig


# Scipy optimizers that are gradient-free (work well with HGLE)
GRADIENT_FREE_OPTIMIZERS = {"COBYLA", "Nelder-Mead", "Powell"}

# Scipy optimizers that benefit from gradients (HGLE can provide via surrogate)
GRADIENT_BASED_OPTIMIZERS = {"L-BFGS-B", "BFGS", "CG", "SLSQP", "TNC"}

# All supported scipy optimizer methods
SUPPORTED_SCIPY_OPTIMIZERS = GRADIENT_FREE_OPTIMIZERS | GRADIENT_BASED_OPTIMIZERS


@dataclass
class HGLEResult:
    """Result from HGLE optimization.

    Attributes:
        eigenvalue: The minimum eigenvalue found.
        optimal_point: The optimal parameter values.
        optimal_parameters: Dictionary mapping parameters to values.
        optimal_circuit: The circuit with optimal parameters bound.
        optimizer_evals: Number of objective evaluations.
        optimizer_time: Time taken for optimization.
        aux_operators_evaluated: Results for auxiliary operators (if any).
        diagnostics: HES diagnostics from optimization.
        kappa_history: Residual fraction κ_r at each iteration.
        selected_regime: HGLE regime selected by AdaptiveHGLE.
    """

    eigenvalue: float
    optimal_point: NDArray[np.float64]
    optimal_parameters: dict
    optimal_circuit: QuantumCircuit
    optimizer_evals: int
    optimizer_time: float
    aux_operators_evaluated: dict | None = None
    diagnostics: HESDiagnostics | None = None
    kappa_history: list[float] | None = None
    selected_regime: str | None = None


class HGLE:
    """HGLE algorithm implementing MinimumEigensolver-like interface.

    Layer 4 in the architecture: provides the standard qiskit-algorithms
    style interface for users who want a complete optimization solution.

    Args:
        sampler: Qiskit Sampler primitive.
        ansatz: Parameterized circuit (typically QAOAAnsatz).
        optimizer: Classical optimizer. Can be:
            - "trust-region": HGLE's co-designed trust-region (default)
            - "adaptive": AdaptiveHGLE with auto-configuration
            - "crvg": SPIDER/STORM-style recursive variance-reduced gradient
              trust region (see CRVGTrustRegion)
            - "qfi-trust-region": Quantum-Fisher-Information-shaped trust
              region (see QFITrustRegion); builds an exact per-axis
              sinusoid model and constrains steps to an ellipsoid defined
              by the QFI matrix rather than a Euclidean ball
            - "spsa": qiskit_algorithms.optimizers.SPSA (simultaneous
              perturbation stochastic approximation), tuned via
              optimizer_options (e.g. {"learning_rate": ..., "perturbation":
              ..., "resamplings": ...})
            - A scipy.optimize.minimize method name (e.g., "COBYLA", "L-BFGS-B",
              "Nelder-Mead", "Powell", "BFGS", "CG", "SLSQP")
            - A callable matching the scipy Minimizer protocol
        hgle_config: Configuration for HGLESampler (if not adaptive).
        adaptive_config: Configuration for AdaptiveHGLE (if adaptive).
        trust_region_config: Configuration for trust-region optimizer.
        crvg_config: Configuration for the CRVG optimizer (if optimizer="crvg").
        qfi_config: Configuration for the QFI trust-region optimizer (if
            optimizer="qfi-trust-region").
        optimizer_options: Options passed to scipy.optimize.minimize. If not provided,
            sensible defaults are used based on the optimizer method.
        bounds: Parameter bounds as sequence of (min, max) tuples. Supported by
            L-BFGS-B, SLSQP, and TNC optimizers.
        initial_point: Initial parameter values.
        callback: Called after each iteration with (iter, params, energy, metadata).

    Example:
        >>> from qiskit.circuit.library import QAOAAnsatz
        >>> from qiskit.primitives import StatevectorSampler
        >>> from qiskit_addon_hgle import HGLE
        >>>
        >>> ansatz = QAOAAnsatz(cost_op, reps=2, flatten=True)
        >>> hgle = HGLE(StatevectorSampler(), ansatz)
        >>> result = hgle.compute_minimum_eigenvalue(cost_op)
        >>>
        >>> print(f"Energy: {result.eigenvalue:.4f}")
        >>> print(f"Regime: {result.selected_regime}")

        Using scipy optimizers:

        >>> # Gradient-free optimizer
        >>> hgle = HGLE(sampler, ansatz, optimizer="Powell")
        >>>
        >>> # Gradient-based optimizer with custom options
        >>> hgle = HGLE(
        ...     sampler, ansatz,
        ...     optimizer="L-BFGS-B",
        ...     optimizer_options={"maxiter": 100, "gtol": 1e-6},
        ...     bounds=[(-np.pi, np.pi)] * ansatz.num_parameters,
        ... )
    """

    def __init__(
        self,
        sampler: BaseSamplerV2,
        ansatz: QuantumCircuit,
        optimizer: str | Callable = "adaptive",
        *,
        hgle_config: HGLEConfig | None = None,
        adaptive_config: AdaptiveConfig | None = None,
        trust_region_config: TrustRegionConfig | None = None,
        crvg_config: CRVGConfig | None = None,
        qfi_config: QFIConfig | None = None,
        optimizer_options: dict[str, Any] | None = None,
        bounds: Sequence[tuple[float, float]] | None = None,
        initial_point: NDArray[np.float64] | None = None,
        callback: Callable[[int, NDArray, float, dict], None] | None = None,
    ):
        self._sampler = sampler
        self._ansatz = ansatz
        self._hgle_config = hgle_config
        self._adaptive_config = adaptive_config
        self._trust_region_config = trust_region_config or TrustRegionConfig()
        self._crvg_config = crvg_config or CRVGConfig()
        self._qfi_config = qfi_config or QFIConfig()
        self._optimizer_options = optimizer_options
        self._bounds = bounds
        self._initial_point = initial_point
        self._callback = callback

        # Normalize and validate optimizer
        if isinstance(optimizer, str):
            if optimizer in ("adaptive", "trust-region"):
                self._optimizer = optimizer
            elif optimizer.lower() == "crvg":
                self._optimizer = "crvg"
            elif optimizer.lower() == "qfi-trust-region":
                self._optimizer = "qfi-trust-region"
            elif optimizer.lower() == "spsa":
                self._optimizer = "spsa"
            else:
                # Try case-insensitive match for scipy methods
                optimizer_upper = optimizer.upper()
                matched = None
                for opt in SUPPORTED_SCIPY_OPTIMIZERS:
                    if opt.upper() == optimizer_upper:
                        matched = opt
                        break
                if matched:
                    self._optimizer = matched
                else:
                    raise ValueError(
                        f"Unknown optimizer: {optimizer}. Supported optimizers are: "
                        f"'adaptive', 'trust-region', 'crvg', 'qfi-trust-region', 'spsa', "
                        f"or scipy methods: {sorted(SUPPORTED_SCIPY_OPTIMIZERS)}"
                    )
        else:
            self._optimizer = optimizer

    @classmethod
    def supports_aux_operators(cls) -> bool:
        """Returns whether auxiliary operators are supported."""
        return False

    def compute_minimum_eigenvalue(
        self,
        operator: SparsePauliOp,
        aux_operators: Sequence[SparsePauliOp] | None = None,
    ) -> HGLEResult:
        """Compute minimum eigenvalue using HGLE.

        Args:
            operator: Cost Hamiltonian.
            aux_operators: Optional auxiliary operators (not currently supported).

        Returns:
            HGLEResult with optimal parameters and diagnostics.
        """
        start_time = time.time()

        n_params = self._ansatz.num_parameters

        if self._initial_point is not None:
            x0 = self._initial_point.copy()
        else:
            rng = np.random.default_rng()
            x0 = rng.uniform(-np.pi, np.pi, n_params)

        if self._optimizer == "adaptive":
            objective = AdaptiveHGLE(
                self._sampler,
                self._ansatz,
                operator,
                config=self._adaptive_config,
            )
            use_trust_region = False
        else:
            objective = HGLESampler(
                self._sampler,
                self._ansatz,
                operator,
                config=self._hgle_config,
            )
            use_trust_region = self._optimizer == "trust-region"

        use_crvg = self._optimizer == "crvg"
        use_qfi_trust_region = self._optimizer == "qfi-trust-region"
        use_spsa = self._optimizer == "spsa"

        if use_trust_region:
            tr_optimizer = HGLETrustRegion(objective, n_params, self._trust_region_config)
            opt_result = tr_optimizer.minimize(x0, track_history=True)
            optimal_point = opt_result.optimal_params
            optimal_value = opt_result.optimal_value
        elif use_crvg:
            crvg_optimizer = CRVGTrustRegion(objective, n_params, self._crvg_config)
            opt_result = crvg_optimizer.minimize(x0, track_history=True)
            optimal_point = opt_result.optimal_params
            optimal_value = opt_result.optimal_value
        elif use_qfi_trust_region:
            qfi_optimizer = QFITrustRegion(
                objective,
                n_params,
                self._qfi_config,
                ansatz=self._ansatz,
                sampler=self._sampler,
            )
            opt_result = qfi_optimizer.minimize(x0, track_history=True)
            optimal_point = opt_result.optimal_params
            optimal_value = opt_result.optimal_value
        elif use_spsa:
            spsa_options = dict(self._optimizer_options or {})
            maxiter = spsa_options.pop("maxiter", 200)
            spsa = SPSA(maxiter=maxiter, **spsa_options)
            spsa_result = spsa.minimize(objective, x0)
            optimal_point = spsa_result.x
            optimal_value = spsa_result.fun
        elif callable(self._optimizer):
            result = self._optimizer(objective, x0)
            optimal_point = result.x
            optimal_value = result.fun
        elif isinstance(self._optimizer, str) and self._optimizer in SUPPORTED_SCIPY_OPTIMIZERS:
            optimal_point, optimal_value = self._run_scipy_optimizer(
                objective, x0, self._optimizer
            )
        else:
            # Default fallback to COBYLA
            optimal_point, optimal_value = self._run_scipy_optimizer(
                objective, x0, "COBYLA"
            )

        diagnostics = None
        selected_regime = None
        kappa_history = []

        if isinstance(objective, AdaptiveHGLE):
            diagnostics = objective.pilot_diagnostics
            selected_regime = objective.selected_regime
            if objective.hgle_sampler:
                kappa_history = objective.hgle_sampler.kappa_history
                eval_count = objective.hgle_sampler.eval_count
            else:
                eval_count = 0
            eval_count += 1
        else:
            diagnostics = objective.get_latest_diagnostics()
            kappa_history = objective.kappa_history
            eval_count = objective.eval_count

        param_dict = {}
        for param, value in zip(self._ansatz.parameters, optimal_point):
            param_dict[param] = value

        optimal_circuit = self._ansatz.assign_parameters(optimal_point)

        return HGLEResult(
            eigenvalue=optimal_value,
            optimal_point=optimal_point,
            optimal_parameters=param_dict,
            optimal_circuit=optimal_circuit,
            optimizer_evals=eval_count,
            optimizer_time=time.time() - start_time,
            diagnostics=diagnostics,
            kappa_history=kappa_history,
            selected_regime=selected_regime,
        )

    def _get_default_options(self, method: str) -> dict[str, Any]:
        """Get default optimizer options for a given scipy method.

        Args:
            method: The scipy.optimize.minimize method name.

        Returns:
            Dictionary of default options appropriate for the method.
        """
        defaults = {
            "COBYLA": {"maxiter": 200, "rhobeg": 0.5},
            "Nelder-Mead": {"maxiter": 200, "xatol": 1e-4, "fatol": 1e-4},
            "Powell": {"maxiter": 200, "ftol": 1e-4, "xtol": 1e-4},
            "L-BFGS-B": {"maxiter": 200, "gtol": 1e-5},
            "BFGS": {"maxiter": 200, "gtol": 1e-5},
            "CG": {"maxiter": 200, "gtol": 1e-5},
            "SLSQP": {"maxiter": 200, "ftol": 1e-6},
            "TNC": {"maxfun": 200, "gtol": 1e-5},
        }
        return defaults.get(method, {"maxiter": 200})

    def _run_scipy_optimizer(
        self,
        objective: HGLESampler | AdaptiveHGLE,
        x0: NDArray[np.float64],
        method: str,
    ) -> tuple[NDArray[np.float64], float]:
        """Run scipy.optimize.minimize with appropriate configuration.

        Args:
            objective: The HGLE objective function (callable).
            x0: Initial parameter values.
            method: The scipy.optimize.minimize method name.

        Returns:
            Tuple of (optimal_point, optimal_value).
        """
        from scipy.optimize import minimize

        # Build options: user options override defaults
        options = self._get_default_options(method)
        if self._optimizer_options:
            options.update(self._optimizer_options)

        # Prepare minimize kwargs
        minimize_kwargs: dict[str, Any] = {
            "method": method,
            "options": options,
        }

        # Add bounds if provided and supported
        if self._bounds is not None:
            if method in {"L-BFGS-B", "SLSQP", "TNC"}:
                minimize_kwargs["bounds"] = self._bounds
            else:
                import warnings
                warnings.warn(
                    f"Bounds are not supported by {method} optimizer and will be ignored.",
                    UserWarning,
                    stacklevel=2,
                )

        # For gradient-based optimizers, provide the gradient method from HGLE
        # This uses finite differences but with HGLE-appropriate step sizes
        if method in GRADIENT_BASED_OPTIMIZERS:
            minimize_kwargs["jac"] = objective.gradient

        result = minimize(objective, x0, **minimize_kwargs)
        return result.x, result.fun

    @property
    def ansatz(self) -> QuantumCircuit:
        """The ansatz circuit."""
        return self._ansatz

    @ansatz.setter
    def ansatz(self, value: QuantumCircuit) -> None:
        """Set the ansatz circuit."""
        self._ansatz = value

    @property
    def initial_point(self) -> NDArray[np.float64] | None:
        """Initial parameter point."""
        return self._initial_point

    @initial_point.setter
    def initial_point(self, value: NDArray[np.float64] | None) -> None:
        """Set initial parameter point."""
        self._initial_point = value
