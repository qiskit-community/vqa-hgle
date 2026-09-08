"""HGLESampler: Stateful HGLE compression wrapper for Qiskit Sampler primitives."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from qiskit.circuit import QuantumCircuit
from qiskit.primitives import BaseSamplerV2
from qiskit.quantum_info import SparsePauliOp

from .compression import CompressionResult
from .diagnostics import HESDiagnostics, compute_hes
from .features import build_ising_features, extract_ising_structure
from .features_higher_order import (
    build_higher_order_features,
    extract_higher_order_structure,
    get_hamiltonian_locality,
)
from .strategies._pipeline import _StrategyPipeline
from .strategies.base import CompressionStrategy
from .strategies.configs import (
    AdaptiveMultiFidelityConfig,
    AdaptiveShotsConfig,
    LayerCollapseConfig,
    SurrogateConfig,
    WarmstartConfig,
)
from .strategies.leverage import LeverageCompression


def _extract_counts(pub_result) -> dict[str, int]:
    """Extract counts from a sampler PubResult, handling different backends.

    This abstracts away differences in how backends return measurement results.

    Args:
        pub_result: A PubResult from sampler.run().result()[i]

    Returns:
        Dictionary mapping bitstrings to counts.

    Raises:
        ValueError: If counts cannot be extracted from the result.
    """
    data = pub_result.data

    for attr in ["meas", "c", "cr"]:
        if hasattr(data, attr):
            bit_array = getattr(data, attr)
            if hasattr(bit_array, "get_counts"):
                return bit_array.get_counts()

    for attr in dir(data):
        if not attr.startswith("_"):
            obj = getattr(data, attr)
            if hasattr(obj, "get_counts"):
                return obj.get_counts()

    raise ValueError(
        f"Could not extract counts from sampler result. "
        f"Available data attributes: {[a for a in dir(data) if not a.startswith('_')]}"
    )


@dataclass
class HGLEConfig:
    """Configuration for HGLESampler.

    Core settings control the basic HGLE algorithm behavior. Strategy settings
    enable optional composable strategies that can be combined freely.

    Attributes:
        rank: Target compression rank (None = auto based on rank_fraction).
        rank_fraction: Fraction of features to keep if rank is None.
        n_samples: Shots per evaluation.
        tau: Boltzmann temperature for weighting.
        track_diagnostics: Whether to compute HES diagnostics.
        warmstart: Enable sample reuse via importance sampling.
        layer_collapse: Fix early QAOA layers to universal values.
        surrogate: Enable GP-based probe screening.
        adaptive_shots: Enable variance-aware shot allocation.
        multi_fidelity: Enable adaptive multi-fidelity compression combining
            SVD, Parity-Basis, and Direct estimation with dynamic weights.
    """

    # Core settings (unchanged)
    rank: int | None = None
    rank_fraction: float = 0.5
    n_samples: int = 1024
    tau: float = 1.0
    track_diagnostics: bool = True

    # Strategy settings (all default to None = disabled)
    warmstart: WarmstartConfig | None = None
    layer_collapse: LayerCollapseConfig | None = None
    surrogate: SurrogateConfig | None = None
    adaptive_shots: AdaptiveShotsConfig | None = None
    multi_fidelity: AdaptiveMultiFidelityConfig | None = None


@dataclass
class HGLEEvaluation:
    """Result from a single HGLE evaluation.

    Attributes:
        energy: Compressed energy estimate.
        compression: Full compression details.
        diagnostics: HES diagnostics (if enabled).
        counts: Raw measurement counts.
        is_surrogate_prediction: Whether this evaluation used a surrogate
            prediction instead of actual quantum measurement.
        raw_mean_energy: Uncompressed sample-mean energy from the same
            measurement counts, or None when this evaluation is a surrogate
            prediction (no real samples were drawn).
        surrogate_predicted_energy: The surrogate's predicted mean energy for
            these params, captured at decision time, when this real
            evaluation happens to be for the exact point the surrogate most
            recently predicted. None otherwise (surrogate disabled, not yet
            ready, or params don't match a pending prediction).
        surrogate_predicted_std: The surrogate's predicted std alongside
            surrogate_predicted_energy. None under the same conditions.
    """

    energy: float
    compression: CompressionResult
    diagnostics: HESDiagnostics | None
    counts: dict[str, int]
    is_surrogate_prediction: bool = False
    raw_mean_energy: float | None = None
    surrogate_predicted_energy: float | None = None
    surrogate_predicted_std: float | None = None


class HGLESampler:
    """HGLE compression wrapper for Qiskit Sampler primitives.

    This class wraps a BaseSamplerV2 and provides compressed energy estimates
    using Hamiltonian-Guided Leverage Embedding. It can be used as a callable
    with any optimizer.

    Layer 2 in the architecture: provides stateful compression on top of
    the pure functions in Layer 1.

    Supports both standard Ising Hamiltonians (Z, ZZ terms) and higher-order
    Hamiltonians (up to 4-body ZZZZ terms like LABS). The appropriate feature
    builder is auto-selected based on Hamiltonian locality.

    Args:
        sampler: Qiskit Sampler primitive.
        ansatz: Parameterized quantum circuit (e.g., QAOAAnsatz).
        cost_operator: The cost Hamiltonian as SparsePauliOp.
        config: HGLE configuration.
        strategy: Compression strategy (default: LeverageCompression).

    Example:
        >>> from qiskit.circuit.library import QAOAAnsatz
        >>> from qiskit.primitives import StatevectorSampler
        >>>
        >>> ansatz = QAOAAnsatz(cost_op, reps=2)
        >>> hgle = HGLESampler(StatevectorSampler(), ansatz, cost_op)
        >>>
        >>> # Use as objective function with any optimizer
        >>> from scipy.optimize import minimize
        >>> result = minimize(hgle, x0, method="COBYLA")
        >>>
        >>> # Also works with higher-order Hamiltonians (e.g., LABS)
        >>> from qiskit_addon_hgle.utils import labs_hamiltonian
        >>> H_labs = labs_hamiltonian(n=7)
        >>> hgle_labs = HGLESampler(sampler, ansatz, H_labs)
    """

    def __init__(
        self,
        sampler: BaseSamplerV2,
        ansatz: QuantumCircuit,
        cost_operator: SparsePauliOp,
        config: HGLEConfig | None = None,
        strategy: CompressionStrategy | None = None,
    ):
        self._sampler = sampler
        self._ansatz = ansatz
        self._cost_operator = cost_operator
        self._config = config or HGLEConfig()
        self._strategy = strategy or LeverageCompression()

        # Identity/constant term of the Hamiltonian. extract_ising_structure and
        # extract_higher_order_structure both drop Z-weight-0 Pauli terms (they only
        # encode interaction structure), so this offset must be added back onto every
        # reported energy for it to match the true Hamiltonian expectation value.
        self._identity_offset = float(
            np.sum(
                [
                    np.real(coeff)
                    for pauli, coeff in zip(cost_operator.paulis, cost_operator.coeffs)
                    if str(pauli).count("Z") == 0
                    and "X" not in str(pauli)
                    and "Y" not in str(pauli)
                ]
            )
        )

        # Auto-detect Hamiltonian locality and use appropriate extraction
        self._locality = get_hamiltonian_locality(cost_operator)

        if self._locality <= 2:
            # Standard Ising Hamiltonian - use existing optimized path
            self._edges, self._coefficients = extract_ising_structure(cost_operator)
            self._interactions = None  # Not needed for Ising
            self._is_higher_order = False
        else:
            # Higher-order Hamiltonian (e.g., LABS with 4-body terms)
            self._interactions, self._coefficients, _ = extract_higher_order_structure(
                cost_operator, max_locality=4
            )
            # Build edges list for compatibility (2-body interactions only)
            self._edges = [
                (inter[0], inter[1])
                for inter in self._interactions
                if len(inter) == 2
            ]
            self._is_higher_order = True

        # Fully decompose before storing: an unbound QAOAAnsatz (and similar
        # circuit-library ansatze) holds its structure as opaque/composite
        # instructions (e.g. PauliEvolution blocks) that most sampler
        # primitives -- including StatevectorSampler -- simulate through a
        # slow generic fallback path rather than unrolling first, the same
        # pathology fixed for exact QFI simulation in qfi.py. Decomposing
        # once here, at construction time, means every later self._sampler.run
        # call operates on a plain-gate circuit regardless of which sampler
        # the caller supplies.
        self._circuit = ansatz.decompose(reps=5)
        if not self._circuit.cregs:
            self._circuit.measure_all()

        self._eval_count = 0
        self._history: list[HGLEEvaluation] = []
        self._prev_params: NDArray[np.float64] | None = None

        # Build internal pipeline if any strategies enabled in config
        self._pipeline = self._build_pipeline()

    def __call__(self, params: NDArray[np.float64]) -> float:
        """Evaluate compressed energy (callable interface for optimizers).

        Args:
            params: QAOA parameters [γ₁, ..., γₚ, β₁, ..., βₚ].

        Returns:
            Compressed energy estimate.
        """
        result = self.evaluate(params)
        return result.energy

    def _build_pipeline(self) -> _StrategyPipeline | None:
        """Build internal pipeline if strategies are configured.

        Returns:
            Pipeline instance if any strategies are enabled, None otherwise.
        """
        config = self._config
        if any([
            config.warmstart,
            config.layer_collapse,
            config.surrogate,
            config.adaptive_shots,
        ]):
            return _StrategyPipeline(config, self._strategy)
        return None

    def evaluate(self, params: NDArray[np.float64]) -> HGLEEvaluation:
        """Full evaluation with diagnostics.

        Args:
            params: QAOA parameters.

        Returns:
            HGLEEvaluation with energy, compression details, and diagnostics.
        """
        self._eval_count += 1

        # If no pipeline, use existing simple path (unchanged behavior)
        if self._pipeline is None:
            return self._evaluate_simple(params)

        # With pipeline, use orchestrated path
        return self._evaluate_with_pipeline(params)

    def _evaluate_simple(self, params: NDArray[np.float64]) -> HGLEEvaluation:
        """Original evaluation path - no strategy pipeline.

        This is the existing implementation, preserved unchanged for
        backward compatibility when no strategies are configured.

        Args:
            params: QAOA parameters.

        Returns:
            HGLEEvaluation with energy, compression details, and diagnostics.
        """
        job = self._sampler.run(
            [(self._circuit, params)],
            shots=self._config.n_samples,
        )
        result = job.result()[0]
        counts = _extract_counts(result)

        # Use appropriate feature builder based on Hamiltonian locality
        if self._is_higher_order:
            A, energies = build_higher_order_features(
                counts, self._interactions, self._coefficients
            )
        else:
            A, energies = build_ising_features(
                counts, self._edges, self._coefficients
            )

        counts_array = np.array(list(counts.values()))

        compression = self._strategy.compress(
            A,
            energies,
            self._coefficients,
            rank=self._config.rank,
            rank_fraction=self._config.rank_fraction,
        )

        diagnostics = None
        if self._config.track_diagnostics:
            diagnostics = compute_hes(
                A,
                energies,
                counts_array,
                self._coefficients,
                tau=self._config.tau,
                rank=compression.rank,
            )

        raw_mean_energy = float(np.average(energies, weights=counts_array)) + self._identity_offset

        evaluation = HGLEEvaluation(
            energy=compression.energy + self._identity_offset,
            compression=compression,
            diagnostics=diagnostics,
            counts=counts,
            raw_mean_energy=raw_mean_energy,
        )

        self._history.append(evaluation)
        self._prev_params = params.copy()
        return evaluation

    def _evaluate_with_pipeline(self, params: NDArray[np.float64]) -> HGLEEvaluation:
        """Evaluation with strategy pipeline.

        This path is used when strategies are configured via HGLEConfig.
        The pipeline handles parameter transformation, sampling strategies,
        and compression delegation.

        Args:
            params: QAOA parameters.

        Returns:
            HGLEEvaluation with energy, compression details, and diagnostics.
        """
        iteration = self._eval_count

        # Prepare (circuit + sampling layers)
        transformed_params, context = self._pipeline.prepare_evaluation(
            params, iteration, self._prev_params
        )

        # Check surrogate screening - may skip quantum evaluation
        if not self._pipeline.should_evaluate(transformed_params, iteration, self._history):
            # Surrogate decided to skip - check if we should return prediction
            predicted_energy = self._pipeline.get_surrogate_prediction(transformed_params)
            if predicted_energy is not None:
                # Return predicted result (aggressive mode - return_predictions=True)
                # Clear warmstart cache when surrogate skips to prevent stale sample reuse.
                # When surrogate skips, parameters have changed but we have no fresh samples,
                # so cached warmstart samples from previous parameters would be misleading.
                self._pipeline.clear_warmstart_cache()

                # Create a minimal evaluation with surrogate prediction
                # No compression details or diagnostics available
                evaluation = HGLEEvaluation(
                    energy=predicted_energy,
                    compression=CompressionResult(
                        energy=predicted_energy,
                        kappa_r=0.0,
                        rank=0,
                        singular_values=np.array([]),
                        leverage_scores=np.array([]),
                    ),
                    diagnostics=None,
                    counts={},  # Empty counts indicates surrogate prediction
                    is_surrogate_prediction=True,
                )
                self._history.append(evaluation)
                self._prev_params = params.copy()
                return evaluation
            # If predicted_energy is None (return_predictions=False), fall through
            # and perform the actual evaluation anyway

        # Execute circuit and collect samples
        job = self._sampler.run(
            [(self._circuit, transformed_params)],
            shots=self._config.n_samples,
        )
        result = job.result()[0]
        counts = _extract_counts(result)

        # Use appropriate feature builder based on Hamiltonian locality
        if self._is_higher_order:
            A, energies = build_higher_order_features(
                counts, self._interactions, self._coefficients
            )
        else:
            A, energies = build_ising_features(
                counts, self._edges, self._coefficients
            )

        counts_array = np.array(list(counts.values()), dtype=np.int64)

        # Warmstart: merge fresh samples with cached samples if enabled
        # Use transformed_params since samples correspond to transformed parameters
        if context.get("warmstart_enabled") and context.get("should_reuse"):
            A_merged, energies_merged, weights = self._pipeline.merge_warmstart_samples(
                A, energies, counts_array, transformed_params, tau=self._config.tau
            )
        else:
            # No warmstart merging - compute weights
            A_merged = A
            energies_merged = energies

            # Adaptive shots: compute importance-based weights
            if context.get("adaptive_shots_enabled"):
                weights = self._pipeline.compute_adaptive_weights(
                    A, energies, counts_array, transformed_params
                )
            else:
                # Uniform weights based on counts
                weights = counts_array.astype(np.float64)
                weights = weights / np.sum(weights)

        # Cache current samples for next iteration's warmstart
        # Use transformed_params since that's what was actually run on the circuit
        if self._config.warmstart is not None:
            self._pipeline.cache_samples_for_warmstart(
                transformed_params, counts, A, energies
            )

        # Compression (delegates to user's strategy via pipeline)
        compression = self._pipeline.compress(
            A_merged,
            energies_merged,
            self._coefficients,
            rank=self._config.rank,
            rank_fraction=self._config.rank_fraction,
        )

        diagnostics = None
        if self._config.track_diagnostics:
            diagnostics = compute_hes(
                A,  # Use original features for diagnostics
                energies,
                counts_array,
                self._coefficients,
                tau=self._config.tau,
                rank=compression.rank,
            )

        # Raw sample mean from the same (pre-merge) samples used for diagnostics.
        raw_mean_energy = float(np.average(energies, weights=counts_array)) + self._identity_offset

        evaluation = HGLEEvaluation(
            energy=compression.energy + self._identity_offset,
            compression=compression,
            diagnostics=diagnostics,
            counts=counts,
            raw_mean_energy=raw_mean_energy,
        )

        self._history.append(evaluation)
        self._prev_params = params.copy()

        # Update pipeline history with actual evaluation
        # This calls on_evaluation_complete hooks which handle caching (warmstart)
        # and history updates (adaptive shots, surrogate)
        calibration = self._pipeline.update_history(evaluation, params=transformed_params)
        if calibration is not None:
            evaluation.surrogate_predicted_energy, evaluation.surrogate_predicted_std = calibration

        return evaluation

    @property
    def eval_count(self) -> int:
        """Number of evaluations performed."""
        return self._eval_count

    @property
    def history(self) -> list[HGLEEvaluation]:
        """History of all evaluations."""
        return self._history

    @property
    def kappa_history(self) -> list[float]:
        """Residual fraction κ_r from each evaluation."""
        return [e.compression.kappa_r for e in self._history]

    @property
    def hes_history(self) -> list[float]:
        """HES score from each evaluation (if diagnostics enabled)."""
        return [e.diagnostics.hes for e in self._history if e.diagnostics is not None]

    @property
    def energy_history(self) -> list[float]:
        """Energy estimate from each evaluation."""
        return [e.energy for e in self._history]

    @property
    def raw_energy_history(self) -> list[float]:
        """Uncompressed sample-mean energy from each real evaluation.

        Surrogate-predicted evaluations (no real samples drawn) are excluded.
        """
        return [
            e.raw_mean_energy for e in self._history if e.raw_mean_energy is not None
        ]

    @property
    def surrogate_calibration_history(self) -> list[tuple[float, float]]:
        """(actual_energy, predicted_energy) pairs for points where the
        surrogate's cached prediction matched a subsequent real evaluation.
        """
        return [
            (e.energy, e.surrogate_predicted_energy)
            for e in self._history
            if e.surrogate_predicted_energy is not None
        ]

    def reset(self) -> None:
        """Reset evaluation counter and history."""
        self._eval_count = 0
        self._history = []
        self._prev_params = None
        # Rebuild pipeline to reset its internal state
        if self._pipeline is not None:
            self._pipeline = self._build_pipeline()

    def get_latest_diagnostics(self) -> HESDiagnostics | None:
        """Get diagnostics from the most recent evaluation."""
        if self._history and self._history[-1].diagnostics:
            return self._history[-1].diagnostics
        return None

    @property
    def config(self) -> HGLEConfig:
        """Current configuration."""
        return self._config

    @property
    def strategy(self) -> CompressionStrategy:
        """Current compression strategy."""
        return self._strategy

    @property
    def edges(self) -> list[tuple[int, int]]:
        """Ising graph edges (2-body interactions only)."""
        return self._edges

    @property
    def coefficients(self) -> NDArray[np.float64]:
        """Hamiltonian coefficient vector."""
        return self._coefficients

    @property
    def interactions(self) -> list[tuple[int, ...]] | None:
        """All interaction tuples (for higher-order Hamiltonians).

        Returns None for standard Ising Hamiltonians (use `edges` instead).
        """
        return self._interactions

    @property
    def locality(self) -> int:
        """Maximum locality of the Hamiltonian (2 for Ising, up to 4 for LABS)."""
        return self._locality

    @property
    def is_higher_order(self) -> bool:
        """Whether the Hamiltonian has higher-order (>2-body) terms."""
        return self._is_higher_order

    def gradient(
        self,
        params: NDArray[np.float64],
        epsilon: float = 1e-4,
        method: str = "param-shift",
    ) -> NDArray[np.float64]:
        """Compute gradient of HGLE energy with respect to parameters.

        This method provides gradients for use with gradient-based scipy optimizers
        (L-BFGS-B, BFGS, CG, SLSQP, TNC).

        Args:
            params: Parameter values at which to compute the gradient.
            epsilon: Step size for finite differences (only used when method is
                "central" or "forward"). Default 1e-4.
            method: Differentiation method:
                - "param-shift" (default): Parameter-shift rule with batched
                  circuit execution. Exact for rotation gates, 2p circuit evals.
                - "central": Central finite differences, 2p circuit evals.
                - "forward": Forward finite differences, p+1 circuit evals.

        Returns:
            Gradient vector of shape (n_params,).

        Example:
            >>> hgle = HGLESampler(sampler, ansatz, cost_op)
            >>> grad = hgle.gradient(params)
            >>> # Use with scipy
            >>> from scipy.optimize import minimize
            >>> result = minimize(hgle, x0, method="L-BFGS-B", jac=hgle.gradient)
        """
        params = np.asarray(params, dtype=np.float64)
        n = len(params)

        if method == "param-shift":
            return self._gradient_param_shift_batched(params)
        elif method == "central":
            return self._gradient_finite_diff(params, epsilon, central=True)
        elif method == "forward":
            return self._gradient_finite_diff(params, epsilon, central=False)
        else:
            raise ValueError(
                f"Unknown gradient method: {method}. "
                "Use 'param-shift', 'central', or 'forward'."
            )

    def _gradient_param_shift_batched(
        self, params: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Compute gradient using parameter-shift rule with batched execution.

        Uses the parameter-shift rule: ∂E/∂θ_i = [E(θ_i + π/2) - E(θ_i - π/2)] / 2

        This implementation batches all 2p shifted parameter sets into a single
        sampler.run() call, which is more efficient for backends that support
        batch execution (hardware, cloud simulators).

        Args:
            params: Parameter values at which to compute the gradient.

        Returns:
            Gradient vector of shape (n_params,).
        """
        n = len(params)
        shift = np.pi / 2

        # Build all shifted parameter sets: [θ+shift_0, θ-shift_0, θ+shift_1, ...]
        shifted_params = []
        for i in range(n):
            params_plus = params.copy()
            params_minus = params.copy()
            params_plus[i] += shift
            params_minus[i] -= shift
            shifted_params.append(params_plus)
            shifted_params.append(params_minus)

        # Batch execute all circuits
        pubs = [(self._circuit, p) for p in shifted_params]
        job = self._sampler.run(pubs, shots=self._config.n_samples)
        results = job.result()

        # Compute HGLE energy for each shifted parameter set
        energies = []
        for idx, pub_result in enumerate(results):
            counts = _extract_counts(pub_result)

            if self._is_higher_order:
                A, sample_energies = build_higher_order_features(
                    counts, self._interactions, self._coefficients
                )
            else:
                A, sample_energies = build_ising_features(
                    counts, self._edges, self._coefficients
                )

            compression = self._strategy.compress(
                A,
                sample_energies,
                self._coefficients,
                rank=self._config.rank,
                rank_fraction=self._config.rank_fraction,
            )
            energies.append(compression.energy)

        # Compute gradients from paired energies
        grad = np.zeros(n)
        for i in range(n):
            e_plus = energies[2 * i]
            e_minus = energies[2 * i + 1]
            grad[i] = (e_plus - e_minus) / 2

        return grad

    def _gradient_finite_diff(
        self,
        params: NDArray[np.float64],
        epsilon: float,
        central: bool = True,
    ) -> NDArray[np.float64]:
        """Compute gradient using finite differences.

        Args:
            params: Parameter values at which to compute the gradient.
            epsilon: Step size for finite differences.
            central: If True, use central differences (2n evals).
                If False, use forward differences (n+1 evals).

        Returns:
            Gradient vector of shape (n_params,).
        """
        n = len(params)
        grad = np.zeros(n)

        if central:
            for i in range(n):
                params_plus = params.copy()
                params_minus = params.copy()
                params_plus[i] += epsilon
                params_minus[i] -= epsilon
                f_plus = self(params_plus)
                f_minus = self(params_minus)
                grad[i] = (f_plus - f_minus) / (2 * epsilon)
        else:
            f0 = self(params)
            for i in range(n):
                params_plus = params.copy()
                params_plus[i] += epsilon
                f_plus = self(params_plus)
                grad[i] = (f_plus - f0) / epsilon

        return grad
