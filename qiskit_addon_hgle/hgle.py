"""HGLE algorithm implementing MinimumEigensolver interface."""

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import NDArray
from qiskit.circuit import QuantumCircuit
from qiskit.primitives import BaseSamplerV2
from qiskit.quantum_info import SparsePauliOp

from .adaptive import AdaptiveConfig, AdaptiveHGLE
from .diagnostics import HESDiagnostics
from .sampler import HGLEConfig, HGLESampler
from .trust_region import HGLETrustRegion, TrustRegionConfig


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
            - A callable matching the scipy Minimizer protocol
        hgle_config: Configuration for HGLESampler (if not adaptive).
        adaptive_config: Configuration for AdaptiveHGLE (if adaptive).
        trust_region_config: Configuration for trust-region optimizer.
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
        initial_point: NDArray[np.float64] | None = None,
        callback: Callable[[int, NDArray, float, dict], None] | None = None,
    ):
        self._sampler = sampler
        self._ansatz = ansatz
        self._optimizer = optimizer
        self._hgle_config = hgle_config
        self._adaptive_config = adaptive_config
        self._trust_region_config = trust_region_config or TrustRegionConfig()
        self._initial_point = initial_point
        self._callback = callback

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

        if use_trust_region:
            tr_optimizer = HGLETrustRegion(objective, n_params, self._trust_region_config)
            opt_result = tr_optimizer.minimize(x0, track_history=True)
            optimal_point = opt_result.optimal_params
            optimal_value = opt_result.optimal_value
        elif callable(self._optimizer) and self._optimizer not in ("adaptive", "trust-region"):
            result = self._optimizer(objective, x0)
            optimal_point = result.x
            optimal_value = result.fun
        else:
            from scipy.optimize import minimize

            result = minimize(objective, x0, method="COBYLA", options={"maxiter": 200})
            optimal_point = result.x
            optimal_value = result.fun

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
