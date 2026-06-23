"""Adaptive multi-fidelity compression combining SVD, Parity-Basis, and Direct.

This module implements the affine combination strategy from the theoretical
framework:

    E_aff = α₁·E_SVD + α₂·E_PB + α₃·E_D

where weights α_i are dynamically adapted based on diagnostic scores (CQS, VRS,
LSS, EES) via the CSS (Composite Strategy Score) formula.

Key benefits:
- Early optimization (exploration): Higher variance reduction via SVD
- Late optimization (exploitation): Higher fidelity via Direct/Parity-Basis
- Smooth transitions: Continuous weight adaptation instead of hard switching
- Landscape-aware: Boosts fidelity strategies on rugged landscapes

Reference: adaptive_compression_theory document, Section 6 (Affine Combination).
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..compression import CompressionResult
from ..diagnostics_multi_fidelity import (
    MultiFidelityDiagnostics,
    apply_stagnation_shift,
    compute_cqs,
    compute_css,
    compute_ees,
    compute_lss_from_energy_history,
    compute_stagnation_indicator,
    compute_vrs,
    compute_weights_from_css,
    estimate_variance_rolling,
)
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

    Args:
        initial_weights: Starting weights (α_SVD, α_PB, α_D). Default: (0.5, 0.3, 0.2).
        weight_bounds: (α_min, α_max) to prevent extreme weights. Default: (0.05, 0.8).
        tau_css: Temperature for CSS softmax weight computation. Default: 1.0.
        lambda_lss: Landscape sensitivity parameter. Default: 1.0.
        tau_lss: LSS threshold separating rugged from smooth. Default: 1.0.
        svd_rank: Fixed rank for SVD strategy. None = use rank_fraction.
        parity_rank_mode: "exact" or "top_k" for ParityBasisCompression.
        tau_boltzmann: Boltzmann temperature for energy weighting. Default: 1.0.
        use_energy_based_ees: Use energy progress in EES (theory-aligned). Default: True.
        enable_stagnation_detection: Detect and respond to optimization stagnation. Default: True.
        stagnation_threshold: EIR below which stagnation is detected. Default: 0.01.
        stagnation_adaptation_rate: Rate of shift toward exploration on stagnation. Default: 0.3.
        enable_dynamic_lss: Compute LSS from energy history. Default: True.
        vrs_cap: Maximum VRS value to prevent extreme weights. Default: 5.0.
        ema_alpha: EMA smoothing factor for weights (0 = no update, 1 = no smoothing). Default: 0.3.
        warmup_iterations: Iterations before using measured variance. Default: 15.

    Example:
        >>> strategy = AdaptiveMultiFidelityCompression()
        >>> # Set context before compression (normally done by handler)
        >>> strategy.set_context(iteration=50, total_budget=200, best_energy=-10.0)
        >>> result = strategy.compress(A, energies, coefficients, rank=10)
        >>> print(f"Affine energy: {result.energy}")
        >>> print(f"Weights: {strategy.weights}")
    """

    initial_weights: tuple[float, float, float] = (0.5, 0.3, 0.2)
    weight_bounds: tuple[float, float] = (0.05, 0.8)
    tau_css: float = 1.0
    lambda_lss: float = 1.0
    tau_lss: float = 1.0
    svd_rank: int | None = None
    parity_rank_mode: str = "exact"
    tau_boltzmann: float = 1.0
    # Theory-aligned features (defaults tuned for stability)
    # Set to True to enable full theory-aligned behavior
    use_energy_based_ees: bool = False  # Pure iteration-based is more stable
    enable_stagnation_detection: bool = False  # Can interfere with natural transitions
    stagnation_threshold: float = 0.01
    stagnation_adaptation_rate: float = 0.3
    enable_dynamic_lss: bool = False  # Energy-based LSS is noisy
    vrs_cap: float = 5.0
    ema_alpha: float = 0.3
    warmup_iterations: int = 15

    # Internal state (managed via set_context from handler)
    _weights: NDArray[np.float64] = field(init=False, repr=False)
    _svd: LeverageCompression = field(init=False, repr=False)
    _parity: ParityBasisCompression = field(init=False, repr=False)
    _direct: DirectCompression = field(init=False, repr=False)
    _iteration: int = field(init=False, repr=False, default=0)
    _total_budget: int = field(init=False, repr=False, default=100)
    _best_energy: float = field(init=False, repr=False, default=float("inf"))
    _initial_energy_gap: float | None = field(init=False, repr=False, default=None)
    _lss: float = field(init=False, repr=False, default=1.0)
    _energy_history: list[float] = field(init=False, repr=False, default_factory=list)
    _cached_diagnostics: MultiFidelityDiagnostics | None = field(
        init=False, repr=False, default=None
    )
    _is_stagnating: bool = field(init=False, repr=False, default=False)
    _eir: float = field(init=False, repr=False, default=1.0)

    def __post_init__(self) -> None:
        """Initialize internal strategies and state."""
        self._weights = np.array(self.initial_weights)
        self._svd = LeverageCompression()
        self._parity = ParityBasisCompression(
            rank_mode=self.parity_rank_mode,  # type: ignore[arg-type]
            tau=self.tau_boltzmann,
        )
        self._direct = DirectCompression(tau=self.tau_boltzmann)
        self._iteration = 0
        self._total_budget = 100
        self._best_energy = float("inf")
        self._initial_energy_gap = None
        self._lss = 1.0
        self._energy_history = []
        self._cached_diagnostics = None
        self._is_stagnating = False
        self._eir = 1.0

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
        if lss is not None:
            self._lss = lss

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
        4. Update diagnostic scores and weights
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

        E_svd = result_svd.energy
        E_pb = result_pb.energy
        E_d = result_d.energy

        # 2. Update weights based on diagnostics
        self._update_weights(
            kappa_r_svd=result_svd.kappa_r,
            kappa_r_pb=result_pb.kappa_r,
            E_svd=E_svd,
            E_pb=E_pb,
            E_d=E_d,
        )

        # 3. Compute affine combination
        α1, α2, α3 = self._weights
        E_aff = α1 * E_svd + α2 * E_pb + α3 * E_d

        # 4. Track energy history
        self._energy_history.append(E_aff)
        if E_aff < self._best_energy:
            self._best_energy = E_aff

        # Set initial energy gap after a few iterations
        if len(self._energy_history) == 5 and self._initial_energy_gap is None:
            self._initial_energy_gap = max(self._energy_history) - min(
                self._energy_history
            )

        # 5. Compute effective kappa_r (weighted average)
        effective_kappa_r = α1 * result_svd.kappa_r + α2 * result_pb.kappa_r
        # α3 * 0.0 for direct (no bias)

        return CompressionResult(
            energy=E_aff,
            kappa_r=effective_kappa_r,
            rank=result_svd.rank,  # Report SVD rank as reference
            singular_values=result_svd.singular_values,
            leverage_scores=result_svd.leverage_scores,
        )

    def _update_weights(
        self,
        kappa_r_svd: float,
        kappa_r_pb: float,
        E_svd: float,
        E_pb: float,
        E_d: float,
    ) -> None:
        """Update weights based on current diagnostic scores.

        Theory-aligned implementation using the CSS formula from the
        theoretical framework with:
        - Energy-based EES (with safeguards)
        - Dynamic LSS estimation from energy history
        - Stagnation detection and exploration shift
        - VRS from measured variance (after warmup)

        Args:
            kappa_r_svd: Residual fraction from SVD.
            kappa_r_pb: Residual fraction from Parity-Basis.
            E_svd: Energy from SVD strategy.
            E_pb: Energy from Parity-Basis strategy.
            E_d: Energy from Direct strategy.
        """
        # Compression Quality Scores (Eq. 6.7: CQS = 1 - κ_r)
        cqs_svd = compute_cqs(kappa_r_svd)
        cqs_pb = compute_cqs(kappa_r_pb)
        cqs_d = 1.0

        # Track per-strategy energy history for variance estimation
        if not hasattr(self, "_energy_history_svd"):
            self._energy_history_svd: list[float] = []
            self._energy_history_pb: list[float] = []
            self._energy_history_d: list[float] = []

        self._energy_history_svd.append(E_svd)
        self._energy_history_pb.append(E_pb)
        self._energy_history_d.append(E_d)

        # Variance Reduction Scores (Eq. 6.8: VRS = σ_D² / σ_i²)
        if len(self._energy_history_d) >= self.warmup_iterations:
            # Compute actual variance from recent history
            var_d = estimate_variance_rolling(self._energy_history_d, window_size=10)
            var_svd = estimate_variance_rolling(self._energy_history_svd, window_size=10)
            var_pb = estimate_variance_rolling(self._energy_history_pb, window_size=10)

            # Ensure non-zero variance for numerical stability
            var_d = max(var_d, 1e-10)
            var_svd = max(var_svd, 1e-10)
            var_pb = max(var_pb, 1e-10)
        else:
            # Early phase: use theoretical variance reduction factors
            var_d = 1.0
            var_svd = 0.5  # SVD reduces variance ~2x
            var_pb = 0.9   # PB has slight reduction

        # Cap VRS to prevent extreme values (practical safeguard)
        vrs_svd = min(compute_vrs(var_d, var_svd), self.vrs_cap)
        vrs_pb = min(compute_vrs(var_d, var_pb), self.vrs_cap)
        vrs_d = 1.0

        # Dynamic LSS estimation (Prop. 6.7 approximation from energy history)
        if self.enable_dynamic_lss and len(self._energy_history) >= 5:
            self._lss = compute_lss_from_energy_history(
                self._energy_history, window_size=10
            )

        # Exploration-Exploitation Score (Eq. 6.11)
        if self.use_energy_based_ees:
            # Theory formula: EES = σ((E_current - E_best)/ΔE_0 - t/T)
            # With safeguard: clamp energy_progress to [-1, 1] to prevent extreme EES
            current_energy = self._energy_history[-1] if self._energy_history else None
            best_energy = self._best_energy if self._best_energy < float("inf") else None
            initial_gap = self._initial_energy_gap

            # Safeguard: if current > best (common during noisy optimization),
            # blend iteration-based and energy-based EES
            if current_energy is not None and best_energy is not None and initial_gap:
                energy_progress = (current_energy - best_energy) / max(initial_gap, 1e-10)
                # Clamp to prevent extreme values when current >> best
                energy_progress = max(-1.0, min(1.0, energy_progress))
                if energy_progress > 0.5:
                    # Mostly use iteration-based when energy is much worse than best
                    ees = compute_ees(
                        iteration=self._iteration,
                        total_budget=self._total_budget,
                    )
                else:
                    ees = compute_ees(
                        iteration=self._iteration,
                        total_budget=self._total_budget,
                        current_energy=current_energy,
                        best_energy=best_energy,
                        initial_energy_gap=initial_gap,
                    )
            else:
                ees = compute_ees(
                    iteration=self._iteration,
                    total_budget=self._total_budget,
                )
        else:
            # Pure iteration-based (simpler, more stable)
            effective_budget = min(self._total_budget, 60)
            ees = compute_ees(
                iteration=self._iteration,
                total_budget=effective_budget,
            )

        # Stagnation detection (Def. 6.15, Prop. 6.16)
        # Only check stagnation after sufficient iterations and in late optimization
        # (stagnation shift in early phase would conflict with natural exploration)
        if (
            self.enable_stagnation_detection
            and len(self._energy_history) >= 15
            and ees < 0.5  # Only in exploitation phase
        ):
            self._is_stagnating, self._eir = compute_stagnation_indicator(
                self._energy_history,
                window_size=10,
                stagnation_threshold=self.stagnation_threshold,
            )
        else:
            self._is_stagnating = False
            self._eir = 1.0

        # Composite Strategy Scores (Eq. 6.12)
        # CSS_i = CQS_i^(1-EES) * VRS_i^EES * exp(λ·1[LSS<τ]·(1-CQS_i))
        css_svd = compute_css(
            cqs_svd, vrs_svd, ees, self._lss, self.tau_lss, self.lambda_lss
        )
        css_pb = compute_css(
            cqs_pb, vrs_pb, ees, self._lss, self.tau_lss, self.lambda_lss
        )
        css_d = compute_css(cqs_d, vrs_d, ees, self._lss, self.tau_lss, self.lambda_lss)

        # Convert to weights via softmax (Eq. 6.20)
        new_weights = compute_weights_from_css(
            (css_svd, css_pb, css_d),
            tau=self.tau_css,
            bounds=self.weight_bounds,
        )

        # Apply stagnation shift if detected (Prop. 6.16)
        if self.enable_stagnation_detection and self._is_stagnating:
            new_weights = apply_stagnation_shift(
                new_weights,
                is_stagnating=True,
                adaptation_rate=self.stagnation_adaptation_rate,
                exploration_weights=(0.7, 0.2, 0.1),
            )

        # Apply EMA smoothing for stability (practical enhancement)
        self._weights = (
            self.ema_alpha * np.array(new_weights)
            + (1 - self.ema_alpha) * self._weights
        )

        # Cache diagnostics
        self._cached_diagnostics = MultiFidelityDiagnostics(
            cqs_svd=cqs_svd,
            cqs_pb=cqs_pb,
            cqs_d=cqs_d,
            vrs_svd=vrs_svd,
            vrs_pb=vrs_pb,
            vrs_d=vrs_d,
            lss=self._lss,
            ees=ees,
            css_svd=css_svd,
            css_pb=css_pb,
            css_d=css_d,
            weights=tuple(float(w) for w in self._weights),
            iteration=self._iteration,
            stagnation_indicator=self._is_stagnating,
            energy_improvement_rate=self._eir,
        )

    def reset(self) -> None:
        """Reset strategy state for new optimization run."""
        self._weights = np.array(self.initial_weights)
        self._iteration = 0
        self._best_energy = float("inf")
        self._initial_energy_gap = None
        self._lss = 1.0
        self._energy_history = []
        self._cached_diagnostics = None
        self._is_stagnating = False
        self._eir = 1.0
        # Reset per-strategy energy histories
        if hasattr(self, "_energy_history_svd"):
            self._energy_history_svd = []
            self._energy_history_pb = []
            self._energy_history_d = []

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
