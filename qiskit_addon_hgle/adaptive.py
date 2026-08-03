"""AdaptiveHGLE: Self-tuning HGLE based on HES diagnostics."""

import warnings
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from qiskit.circuit import QuantumCircuit
from qiskit.primitives import BaseSamplerV2
from qiskit.quantum_info import SparsePauliOp

from .diagnostics import HESDiagnostics
from .sampler import HGLEConfig, HGLEEvaluation, HGLESampler
from .strategies.adaptive_rank import AdaptiveRankCompression
from .strategies.base import CompressionStrategy
from .strategies.configs import AdaptiveMultiFidelityConfig
from .strategies.leverage import LeverageCompression
from .strategies.multi_fidelity import AdaptiveMultiFidelityCompression


@dataclass
class AdaptiveConfig:
    """Configuration for AdaptiveHGLE.

    Attributes:
        threshold_standard: HES threshold for standard mode (≥0.5).
        threshold_tuned: HES threshold for tuned mode (≥0.35).
        threshold_aggressive: HES threshold for aggressive mode (≥0.25).
        n_pilot_samples: Shots for pilot sampling to estimate HES.
        eds_critical: Critical EDS threshold.
        scs_critical: Critical SCS threshold.
        wcs_critical: Critical WCS threshold.
        sss_critical: Critical SSS threshold.
        use_multi_fidelity: Whether to use adaptive multi-fidelity compression.
            When True, uses AdaptiveMultiFidelityCompression as the strategy,
            which dynamically combines SVD, Parity-Basis, and Direct estimation.
        multi_fidelity_config: Configuration for multi-fidelity compression.
            Only used when use_multi_fidelity=True.
    """

    threshold_standard: float = 0.5
    threshold_tuned: float = 0.35
    threshold_aggressive: float = 0.25
    n_pilot_samples: int = 512
    eds_critical: float = 0.25
    scs_critical: float = 0.2
    wcs_critical: float = 0.2
    sss_critical: float = 0.1
    use_multi_fidelity: bool = False
    multi_fidelity_config: AdaptiveMultiFidelityConfig | None = None


class AdaptiveHGLE:
    """Self-tuning HGLE that adapts configuration based on HES diagnostics.

    Layer 3 in the architecture: automatically selects HGLE configuration
    based on the HES diagnostic scores, following the decision framework
    from the problem_instances paper.

    Decision logic:
    - HES ≥ 0.5: Standard HGLE (rank_fraction=0.5, τ=1.0)
    - HES ∈ [0.35, 0.5): Tuned HGLE (apply component-specific fixes)
    - HES ∈ [0.25, 0.35): Aggressive tuning
    - HES < 0.25: Fall back to alternative (raises warning)

    Args:
        sampler: Qiskit Sampler primitive.
        ansatz: Parameterized quantum circuit.
        cost_operator: Cost Hamiltonian.
        config: Adaptive configuration.

    Example:
        >>> adaptive = AdaptiveHGLE(sampler, ansatz, cost_op)
        >>>
        >>> # Auto-configures based on pilot sampling
        >>> result = scipy.optimize.minimize(adaptive, x0, method="COBYLA")
        >>>
        >>> # Check what configuration was selected
        >>> print(f"Selected regime: {adaptive.selected_regime}")
        >>> print(f"HES: {adaptive.pilot_diagnostics.hes:.2f}")
    """

    def __init__(
        self,
        sampler: BaseSamplerV2,
        ansatz: QuantumCircuit,
        cost_operator: SparsePauliOp,
        config: AdaptiveConfig | None = None,
    ):
        self._sampler = sampler
        self._ansatz = ansatz
        self._cost_operator = cost_operator
        self._config = config or AdaptiveConfig()

        self._pilot_diagnostics: HESDiagnostics | None = None
        self._selected_regime: str | None = None
        self._hgle_sampler: HGLESampler | None = None
        self._initialized = False

    def __call__(self, params: NDArray[np.float64]) -> float:
        """Evaluate compressed energy with adaptive configuration.

        On first call, runs pilot sampling to determine HES and
        auto-configures the HGLE sampler.
        """
        if not self._initialized:
            self._initialize(params)

        return self._hgle_sampler(params)

    def evaluate(self, params: NDArray[np.float64]) -> HGLEEvaluation:
        """Full evaluation with diagnostics.

        Args:
            params: QAOA parameters.

        Returns:
            HGLEEvaluation with energy, compression details, and diagnostics.
        """
        if not self._initialized:
            self._initialize(params)

        return self._hgle_sampler.evaluate(params)

    def _initialize(self, params: NDArray[np.float64]) -> None:
        """Run pilot sampling and configure HGLE based on HES."""
        pilot_config = HGLEConfig(
            n_samples=self._config.n_pilot_samples,
            track_diagnostics=True,
        )
        pilot_sampler = HGLESampler(
            self._sampler, self._ansatz, self._cost_operator, pilot_config
        )

        pilot_result = pilot_sampler.evaluate(params)
        self._pilot_diagnostics = pilot_result.diagnostics

        if self._pilot_diagnostics is None:
            raise RuntimeError("Failed to compute pilot diagnostics")

        hes = self._pilot_diagnostics.hes

        if hes >= self._config.threshold_standard:
            self._selected_regime = "standard"
            config, strategy = self._standard_config()
        elif hes >= self._config.threshold_tuned:
            self._selected_regime = "tuned"
            config, strategy = self._tuned_config()
        elif hes >= self._config.threshold_aggressive:
            self._selected_regime = "aggressive"
            config, strategy = self._aggressive_config()
        else:
            self._selected_regime = "alternative"
            self._warn_low_hes()
            config, strategy = self._aggressive_config()

        self._hgle_sampler = HGLESampler(
            self._sampler,
            self._ansatz,
            self._cost_operator,
            config=config,
            strategy=strategy,
        )

        self._initialized = True

    def _standard_config(self) -> tuple[HGLEConfig, CompressionStrategy]:
        """Standard HGLE configuration for HES ≥ 0.5."""
        strategy: CompressionStrategy

        if self._config.use_multi_fidelity:
            mf_config = self._config.multi_fidelity_config or AdaptiveMultiFidelityConfig()
            strategy = AdaptiveMultiFidelityCompression(
                initial_weights=mf_config.initial_weights,
                weight_bounds=mf_config.weight_bounds,
                tau_css=mf_config.tau_css,
                lambda_lss=mf_config.lambda_lss,
                tau_lss=mf_config.tau_lss,
                svd_rank=mf_config.svd_rank,
                parity_rank_mode=mf_config.parity_rank_mode,
                tau_boltzmann=mf_config.tau_boltzmann,
            )
            config = HGLEConfig(
                rank_fraction=0.5,
                n_samples=1024,
                tau=1.0,
                multi_fidelity=mf_config,
            )
        else:
            strategy = LeverageCompression()
            config = HGLEConfig(
                rank_fraction=0.5,
                n_samples=1024,
                tau=1.0,
            )

        return config, strategy

    def _tuned_config(self) -> tuple[HGLEConfig, CompressionStrategy]:
        """Tuned HGLE configuration based on bottleneck component."""
        diag = self._pilot_diagnostics

        rank_fraction = 0.5
        n_samples = 1024
        tau = 1.0
        strategy: CompressionStrategy

        if self._config.use_multi_fidelity:
            mf_config = self._config.multi_fidelity_config or AdaptiveMultiFidelityConfig()
            strategy = AdaptiveMultiFidelityCompression(
                initial_weights=mf_config.initial_weights,
                weight_bounds=mf_config.weight_bounds,
                tau_css=mf_config.tau_css,
                lambda_lss=mf_config.lambda_lss,
                tau_lss=mf_config.tau_lss,
                svd_rank=mf_config.svd_rank,
                parity_rank_mode=mf_config.parity_rank_mode,
                tau_boltzmann=mf_config.tau_boltzmann,
            )
        else:
            strategy = LeverageCompression()

            if diag.scs < 0.4:
                rank_fraction = 0.7
                strategy = AdaptiveRankCompression(kappa_threshold=0.2)

        if diag.wcs < 0.35:
            tau = 0.5

        if diag.sss < 0.25:
            n_samples = 2048

        if diag.eds < 0.4:
            n_samples = max(n_samples, 2048)

        mf_cfg = self._config.multi_fidelity_config if self._config.use_multi_fidelity else None
        config = HGLEConfig(
            rank_fraction=rank_fraction,
            n_samples=n_samples,
            tau=tau,
            multi_fidelity=mf_cfg,
        )

        return config, strategy

    def _aggressive_config(self) -> tuple[HGLEConfig, CompressionStrategy]:
        """Aggressive HGLE configuration for HES ∈ [0.25, 0.35)."""
        strategy: CompressionStrategy

        if self._config.use_multi_fidelity:
            mf_config = self._config.multi_fidelity_config or AdaptiveMultiFidelityConfig()
            strategy = AdaptiveMultiFidelityCompression(
                initial_weights=mf_config.initial_weights,
                weight_bounds=mf_config.weight_bounds,
                tau_css=mf_config.tau_css,
                lambda_lss=mf_config.lambda_lss,
                tau_lss=mf_config.tau_lss,
                svd_rank=mf_config.svd_rank,
                parity_rank_mode=mf_config.parity_rank_mode,
                tau_boltzmann=mf_config.tau_boltzmann,
            )
            config = HGLEConfig(
                rank_fraction=0.8,
                n_samples=4096,
                tau=0.3,
                multi_fidelity=mf_config,
            )
        else:
            strategy = AdaptiveRankCompression(kappa_threshold=0.15, max_rank=100)
            config = HGLEConfig(
                rank_fraction=0.8,
                n_samples=4096,
                tau=0.3,
            )

        return config, strategy

    def _warn_low_hes(self) -> None:
        """Warn user about low HES score."""
        warnings.warn(
            f"HES = {self._pilot_diagnostics.hes:.2f} < 0.25. "
            f"HGLE may not be effective. Consider neural surrogate or "
            f"direct gradient methods. Bottleneck: {self._pilot_diagnostics.bottleneck}",
            UserWarning,
            stacklevel=4,
        )

    @property
    def pilot_diagnostics(self) -> HESDiagnostics | None:
        """HES diagnostics from pilot sampling."""
        return self._pilot_diagnostics

    @property
    def selected_regime(self) -> str | None:
        """Selected configuration regime."""
        return self._selected_regime

    @property
    def hgle_sampler(self) -> HGLESampler | None:
        """The configured HGLESampler instance."""
        return self._hgle_sampler

    @property
    def config(self) -> AdaptiveConfig:
        """Adaptive configuration."""
        return self._config

    @property
    def is_initialized(self) -> bool:
        """Whether pilot sampling has been performed."""
        return self._initialized

    def reset(self) -> None:
        """Reset to uninitialized state."""
        self._pilot_diagnostics = None
        self._selected_regime = None
        self._hgle_sampler = None
        self._initialized = False

    @property
    def eval_count(self) -> int:
        """Number of evaluations performed (excluding pilot)."""
        if self._hgle_sampler is None:
            return 0
        return self._hgle_sampler.eval_count

    @property
    def history(self) -> list[HGLEEvaluation]:
        """History of evaluations (excluding pilot)."""
        if self._hgle_sampler is None:
            return []
        return self._hgle_sampler.history

    def gradient(
        self,
        params: NDArray[np.float64],
        epsilon: float = 1e-4,
        method: str = "param-shift",
    ) -> NDArray[np.float64]:
        """Compute gradient of HGLE energy with respect to parameters.

        This method provides gradients for use with gradient-based scipy optimizers
        (L-BFGS-B, BFGS, CG, SLSQP, TNC).

        After initialization (first __call__), delegates to the underlying
        HGLESampler's gradient method. Before initialization, uses finite
        differences through __call__ which triggers pilot sampling.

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
        """
        # If initialized, delegate to HGLESampler for optimized batched execution
        if self._initialized and self._hgle_sampler is not None:
            return self._hgle_sampler.gradient(params, epsilon=epsilon, method=method)

        # Before initialization, use finite differences through __call__
        # This will trigger pilot sampling on first call
        params = np.asarray(params, dtype=np.float64)
        n = len(params)
        grad = np.zeros(n)

        if method == "param-shift":
            # Fall back to central diff - can't batch before initialization
            shift = np.pi / 2
            for i in range(n):
                params_plus = params.copy()
                params_minus = params.copy()
                params_plus[i] += shift
                params_minus[i] -= shift
                f_plus = self(params_plus)
                f_minus = self(params_minus)
                grad[i] = (f_plus - f_minus) / 2
        elif method == "central":
            for i in range(n):
                params_plus = params.copy()
                params_minus = params.copy()
                params_plus[i] += epsilon
                params_minus[i] -= epsilon
                f_plus = self(params_plus)
                f_minus = self(params_minus)
                grad[i] = (f_plus - f_minus) / (2 * epsilon)
        elif method == "forward":
            f0 = self(params)
            for i in range(n):
                params_plus = params.copy()
                params_plus[i] += epsilon
                f_plus = self(params_plus)
                grad[i] = (f_plus - f0) / epsilon
        else:
            raise ValueError(
                f"Unknown gradient method: {method}. "
                "Use 'param-shift', 'central', or 'forward'."
            )

        return grad
