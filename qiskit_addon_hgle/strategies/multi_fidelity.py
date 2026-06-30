"""Adaptive multi-fidelity compression combining SVD, Parity-Basis, and Direct.

This module implements the affine combination strategy from the theoretical
framework:

    E_aff = α₁·E_SVD + α₂·E_PB + α₃·E_D

where weights α_i are dynamically adapted based on diagnostic scores (CQS, VRS,
LSS, EES) via the CSS (Composite Strategy Score) formula.

The implementation uses a decoupled policy architecture:
- Scorers compute individual diagnostics (CQS, VRS, BDS, EES, LSS)
- WeightPolicy converts diagnostics to weights
- Modifiers post-process weights (EMA smoothing, stagnation shift)

This separation enables independent testing, easy composition, and swappable
weight policies while maintaining backward compatibility with the original API.

Reference: adaptive_compression_theory document, Section 6 (Affine Combination).
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..compression import CompressionResult
from ..diagnostics_multi_fidelity import MultiFidelityDiagnostics
from ..policies import CSSWeightPolicy, PolicyInput, WeightPolicy
from .direct import DirectCompression
from .leverage import LeverageCompression
from .parity_basis import ParityBasisCompression


@dataclass
class AdaptiveMultiFidelityCompression:
    """Adaptive multi-fidelity compression using affine combination.

    Implements the affine combination estimator:
        E_aff = α₁·E_SVD + α₂·E_PB + α₃·E_D

    where weights are dynamically adapted based on CSS scores (CQS, VRS, LSS,
    EES) to balance bias and variance across optimization phases.

    This strategy:
    - Uses SVD (LeverageCompression) for variance reduction (exploration)
    - Uses Parity-Basis for exact coefficients (transition)
    - Uses Direct for full fidelity (exploitation)
    - Adapts weights based on optimization progress and landscape geometry

    The strategy maintains internal state (iteration count, best energy, weight
    history) that is updated via the `set_context` method called by the
    pipeline handler before each compression.

    Architecture:
        This class uses a decoupled policy architecture internally:
        - CSSWeightPolicy computes weights from diagnostic scores
        - Scorers (CQS, VRS, BDS, EES, LSS) compute individual diagnostics
        - Modifiers (EMA, Stagnation) post-process weights

        Advanced users can inject a custom WeightPolicy via the `policy`
        parameter for alternative weight adaptation strategies.

    Args:
        initial_weights: Starting weights (α_SVD, α_PB, α_D). Default: (0.5, 0.3, 0.2).
        weight_bounds: (α_min, α_max) to prevent extreme weights. Default: (0.05, 0.8).
        tau_css: Temperature for CSS softmax weight computation. Default: 1.0.
        lambda_lss: Landscape sensitivity parameter. Default: 1.0.
        tau_lss: LSS threshold separating rugged from smooth. Default: 1.0.
        svd_rank: Fixed rank for SVD strategy. None = use rank_fraction.
        parity_rank_mode: "exact" or "top_k" for ParityBasisCompression.
        tau_boltzmann: Temperature for energy weighting (0.0 = count-proportional).
        use_energy_based_ees: Use energy progress in EES. Default: False.
        enable_stagnation_detection: Detect and respond to stagnation. Default: False.
        stagnation_threshold: EIR below which stagnation is detected. Default: 0.01.
        stagnation_adaptation_rate: Rate of shift on stagnation. Default: 0.3.
        enable_dynamic_lss: Compute LSS from energy history. Default: False.
        enable_bias_detection: Detect systematic bias (for irregular topologies).
        vrs_cap: Maximum VRS value. Default: 5.0.
        ema_alpha: EMA smoothing factor. Default: 0.3.
        warmup_iterations: Iterations before using measured variance. Default: 15.
        policy: Optional custom WeightPolicy. If None, uses CSSWeightPolicy.

    Example:
        >>> strategy = AdaptiveMultiFidelityCompression()
        >>> strategy.set_context(iteration=50, total_budget=200, best_energy=-10.0)
        >>> result = strategy.compress(A, energies, coefficients, rank=10)
        >>> print(f"Affine energy: {result.energy}")
        >>> print(f"Weights: {strategy.weights}")

        >>> # With custom policy
        >>> from qiskit_addon_hgle.policies import FixedWeightPolicy
        >>> strategy = AdaptiveMultiFidelityCompression(
        ...     policy=FixedWeightPolicy.uniform()
        ... )
    """

    # Core CSS parameters
    initial_weights: tuple[float, float, float] = (0.5, 0.3, 0.2)
    weight_bounds: tuple[float, float] = (0.05, 0.8)
    tau_css: float = 1.0
    lambda_lss: float = 1.0
    tau_lss: float = 1.0

    # Strategy configuration
    svd_rank: int | None = None
    parity_rank_mode: str = "exact"
    tau_boltzmann: float = 0.0  # Count-proportional weights (not Boltzmann)

    # Feature flags (for backward compatibility)
    use_energy_based_ees: bool = False
    enable_stagnation_detection: bool = False
    stagnation_threshold: float = 0.01
    stagnation_adaptation_rate: float = 0.3
    enable_dynamic_lss: bool = False
    enable_bias_detection: bool = False

    # VRS and smoothing parameters
    vrs_cap: float = 5.0
    ema_alpha: float = 0.3
    warmup_iterations: int = 15

    # Optional custom policy (advanced usage)
    policy: WeightPolicy | None = None

    # Internal state (managed via set_context)
    _weights: NDArray[np.float64] = field(init=False, repr=False)
    _svd: LeverageCompression = field(init=False, repr=False)
    _parity: ParityBasisCompression = field(init=False, repr=False)
    _direct: DirectCompression = field(init=False, repr=False)
    _policy: WeightPolicy = field(init=False, repr=False)
    _iteration: int = field(init=False, repr=False, default=0)
    _total_budget: int = field(init=False, repr=False, default=100)
    _best_energy: float = field(init=False, repr=False, default=float("inf"))
    _initial_energy_gap: float | None = field(init=False, repr=False, default=None)
    _energy_history: list[float] = field(init=False, repr=False, default_factory=list)
    _cached_diagnostics: MultiFidelityDiagnostics | None = field(
        init=False, repr=False, default=None
    )

    def __post_init__(self) -> None:
        """Initialize strategies and policy."""
        self._weights = np.array(self.initial_weights)

        # Initialize compression strategies
        self._svd = LeverageCompression()
        self._parity = ParityBasisCompression(
            rank_mode=self.parity_rank_mode,  # type: ignore[arg-type]
            tau=self.tau_boltzmann,
        )
        self._direct = DirectCompression(tau=self.tau_boltzmann)

        # Initialize weight policy
        if self.policy is not None:
            self._policy = self.policy
        else:
            # Build CSSWeightPolicy from parameters
            self._policy = CSSWeightPolicy.from_legacy_params(
                initial_weights=self.initial_weights,
                weight_bounds=self.weight_bounds,
                tau_css=self.tau_css,
                lambda_lss=self.lambda_lss,
                tau_lss=self.tau_lss,
                vrs_cap=self.vrs_cap,
                ema_alpha=self.ema_alpha,
                warmup_iterations=self.warmup_iterations,
                enable_bias_detection=self.enable_bias_detection,
                enable_dynamic_lss=self.enable_dynamic_lss,
                enable_stagnation_detection=self.enable_stagnation_detection,
            )

        # Initialize state
        self._iteration = 0
        self._total_budget = 100
        self._best_energy = float("inf")
        self._initial_energy_gap = None
        self._energy_history = []
        self._cached_diagnostics = None

    def set_context(
        self,
        iteration: int | None = None,
        total_budget: int | None = None,
        best_energy: float | None = None,
        initial_energy_gap: float | None = None,
        lss: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Set optimization context for weight updates.

        This method is called by the pipeline handler's on_prepare hook
        to provide optimization context that the strategy needs for
        computing dynamic weights.

        Args:
            iteration: Current iteration number.
            total_budget: Total planned iterations.
            best_energy: Best energy seen so far.
            initial_energy_gap: Energy range for EES normalization.
            lss: Pre-computed Landscape Smoothness Score.
            extra: Additional context from handler.
        """
        if iteration is not None:
            self._iteration = iteration
        if total_budget is not None:
            self._total_budget = total_budget
        if best_energy is not None:
            self._best_energy = best_energy
        if initial_energy_gap is not None:
            self._initial_energy_gap = initial_energy_gap

    def compress(
        self,
        A: NDArray[np.float64],
        energies: NDArray[np.float64],
        coefficients: NDArray[np.float64],
        *,
        rank: int | None = None,
        rank_fraction: float = 0.5,
    ) -> CompressionResult:
        """Compute affine combination of three estimators.

        Algorithm:
        1. Compute E_SVD via LeverageCompression
        2. Compute E_PB via ParityBasisCompression
        3. Compute E_D via DirectCompression
        4. Update weights via policy
        5. Return E_aff = α₁·E_SVD + α₂·E_PB + α₃·E_D

        Args:
            A: Feature matrix (n_samples × n_features).
            energies: Energy for each sample.
            coefficients: Hamiltonian coefficient vector.
            rank: Target rank for SVD (overrides svd_rank if set).
            rank_fraction: Fraction of features if rank is None.

        Returns:
            CompressionResult with affine combination energy and diagnostics.
        """
        # Use configured rank or fallback to parameter
        effective_rank = self.svd_rank if self.svd_rank is not None else rank

        # 1. Compute all three energy estimates
        result_svd = self._svd.compress(
            A, energies, coefficients, rank=effective_rank, rank_fraction=rank_fraction
        )
        result_pb = self._parity.compress(
            A, energies, coefficients, rank=effective_rank, rank_fraction=rank_fraction
        )
        result_d = self._direct.compress(A, energies, coefficients)

        # 2. Build policy input
        policy_input = PolicyInput(
            energies={
                "svd": result_svd.energy,
                "parity": result_pb.energy,
                "direct": result_d.energy,
            },
            kappas={
                "svd": result_svd.kappa_r,
                "parity": result_pb.kappa_r,
                "direct": 0.0,  # Direct has no compression
            },
            iteration=self._iteration,
            total_budget=self._total_budget,
            best_energy=self._best_energy,
            extra={
                "initial_energy_gap": self._initial_energy_gap,
            },
        )

        # 3. Get weights from policy
        policy_output = self._policy.update(policy_input)

        # 4. Update internal weights
        self._weights = np.array([
            policy_output.weights.get("svd", self.initial_weights[0]),
            policy_output.weights.get("parity", self.initial_weights[1]),
            policy_output.weights.get("direct", self.initial_weights[2]),
        ])

        # 5. Compute affine combination
        α1, α2, α3 = self._weights
        E_aff = α1 * result_svd.energy + α2 * result_pb.energy + α3 * result_d.energy

        # Track energy history
        self._energy_history.append(E_aff)
        if E_aff < self._best_energy:
            self._best_energy = E_aff

        # Set initial energy gap after a few iterations
        if len(self._energy_history) == 5 and self._initial_energy_gap is None:
            self._initial_energy_gap = max(self._energy_history) - min(
                self._energy_history
            )

        # Compute effective kappa_r (weighted average)
        effective_kappa_r = α1 * result_svd.kappa_r + α2 * result_pb.kappa_r

        # Cache diagnostics (convert policy output to MultiFidelityDiagnostics)
        self._cached_diagnostics = self._build_diagnostics(policy_output)

        return CompressionResult(
            energy=E_aff,
            kappa_r=effective_kappa_r,
            rank=result_svd.rank,
            singular_values=result_svd.singular_values,
            leverage_scores=result_svd.leverage_scores,
        )

    def _build_diagnostics(
        self, policy_output: Any
    ) -> MultiFidelityDiagnostics:
        """Convert policy output to MultiFidelityDiagnostics for backward compatibility."""
        diag = policy_output.diagnostics

        return MultiFidelityDiagnostics(
            cqs_svd=diag.get("cqs_svd", 1.0),
            cqs_pb=diag.get("cqs_parity", 1.0),
            cqs_d=diag.get("cqs_direct", 1.0),
            vrs_svd=diag.get("vrs_svd", 1.0),
            vrs_pb=diag.get("vrs_parity", 1.0),
            vrs_d=diag.get("vrs_direct", 1.0),
            bds_svd=diag.get("bds_svd"),
            bds_pb=diag.get("bds_parity"),
            bds_d=diag.get("bds_direct"),
            lss=diag.get("lss", 1.0),
            ees=diag.get("ees", 0.5),
            css_svd=diag.get("css_svd", 1.0),
            css_pb=diag.get("css_parity", 1.0),
            css_d=diag.get("css_direct", 1.0),
            weights=tuple(float(w) for w in self._weights),
            iteration=self._iteration,
        )

    def reset(self) -> None:
        """Reset strategy state for new optimization run."""
        self._weights = np.array(self.initial_weights)
        self._iteration = 0
        self._best_energy = float("inf")
        self._initial_energy_gap = None
        self._energy_history = []
        self._cached_diagnostics = None
        self._policy.reset()

    @property
    def weights(self) -> tuple[float, float, float]:
        """Current weights (α_SVD, α_PB, α_D)."""
        return tuple(float(w) for w in self._weights)

    @property
    def diagnostics(self) -> MultiFidelityDiagnostics | None:
        """Most recent diagnostic scores."""
        return self._cached_diagnostics

    @property
    def iteration(self) -> int:
        """Current iteration count."""
        return self._iteration

    @property
    def best_energy(self) -> float:
        """Best energy seen so far."""
        return self._best_energy
