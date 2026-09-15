"""AdaptiveHGLE: Self-tuning HGLE based on HES diagnostics."""

import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from numpy.typing import NDArray
from qiskit.circuit import QuantumCircuit
from qiskit.primitives import BaseSamplerV2
from qiskit.quantum_info import SparsePauliOp

from .diagnostics import HESDiagnostics
from .features import build_ising_features
from .features_higher_order import build_higher_order_features
from .sampler import HGLEConfig, HGLEEvaluation, HGLESampler
from .strategies.adaptive_rank import AdaptiveRankCompression
from .strategies.base import CompressionStrategy
from .strategies.configs import AdaptiveMultiFidelityConfig
from .strategies.leverage import LeverageCompression
from .strategies.multi_fidelity import AdaptiveMultiFidelityCompression
from .trust_region import TrustRegionResult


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

        low_wcs = diag.wcs < 0.35
        if low_wcs:
            tau = 0.5

        if self._config.use_multi_fidelity:
            mf_config = self._config.multi_fidelity_config or AdaptiveMultiFidelityConfig()
            tau_boltzmann = 0.5 if low_wcs else mf_config.tau_boltzmann
            strategy = AdaptiveMultiFidelityCompression(
                initial_weights=mf_config.initial_weights,
                weight_bounds=mf_config.weight_bounds,
                tau_css=mf_config.tau_css,
                lambda_lss=mf_config.lambda_lss,
                tau_lss=mf_config.tau_lss,
                svd_rank=mf_config.svd_rank,
                parity_rank_mode=mf_config.parity_rank_mode,
                tau_boltzmann=tau_boltzmann,
            )
        else:
            strategy = LeverageCompression()

            if diag.scs < 0.4:
                rank_fraction = 0.7
                strategy = AdaptiveRankCompression(kappa_threshold=0.2)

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


@dataclass
class CELConfig:
    """Configuration for CEL (Compression Error over the Landscape) tracking.

    CEL is an experimental drift signal, not a validated performance
    improvement. On a 9-instance MaxCut/MIS sweep comparing
    ``QFITrustRegion``+GP-surrogate with and without CEL-triggered
    mid-run retuning, the effect was mixed and problem-dependent: better
    final values on 5/9 cases (concentrated in MaxCut), worse on 4/9
    (concentrated in MIS); fewer evaluations on 3/9 cases (MIS, where it
    retuned aggressively -- 4-6 times per run) and more on the other 6.
    Averaged across all 9 cases the effect washes out (mean final-value
    delta -0.014, mean eval-count delta -2.6 vs. no retuning) -- there is
    no consistent win to expect out of the box. Enable it to monitor or
    experiment with retuning on your own problem class, not on the
    expectation of a guaranteed improvement.

    Attributes:
        ema_beta: Exponential-moving-average smoothing factor applied to
            the per-call CEL value (0 < ema_beta <= 1). Higher values
            track recent calls more closely; lower values smooth out
            single-call noise. 0.3 was used in the sweep above.
        trigger_ratio: CEL is considered "triggered" once the EMA reaches
            ``trigger_ratio`` times the baseline (see ``baseline_calls``).
            None disables triggering entirely -- CEL is still computed
            and exposed via ``cel_history``/``cel_ema`` for the caller to
            act on manually, but ``.triggered`` never becomes True. 2.0
            was used in the sweep above.
        baseline_calls: Number of initial real evaluations averaged to
            form the CEL baseline that ``trigger_ratio`` is measured
            against.
        min_calls_before_trigger: Minimum number of real evaluations
            before ``.triggered`` can become True, so the trigger check
            never fires against a baseline computed from too few points.
        floor: Minimum denominator used when normalizing CEL by the
            per-call sample-energy standard deviation, avoiding a
            division blow-up when that std is near zero.
    """

    ema_beta: float = 0.3
    trigger_ratio: float | None = None
    baseline_calls: int = 5
    min_calls_before_trigger: int = 10
    floor: float = 1e-3


class CELAdaptiveHGLE(AdaptiveHGLE):
    """AdaptiveHGLE that additionally tracks CEL on every real evaluation.

    CEL (Compression Error over the Landscape) is
    ``|compressed_energy - raw_mean_energy| / max(std(sample_energies), floor)``
    computed from the same measurement counts as the real evaluation --
    a live signal for how much the current compression strategy's energy
    estimate is diverging from the raw sample mean, relative to the
    sampling noise at this point. It is tracked via an EMA and, when
    ``CELConfig.trigger_ratio`` is set, a ``.triggered`` flag that becomes
    True once the EMA crosses that ratio times a fixed early-call baseline.

    This class only computes and exposes the signal -- it takes no
    action on its own. Pairing ``.triggered`` with an actual retune
    (e.g. constructing a fresh ``CELAdaptiveHGLE`` and wiring
    ``stop_callback=lambda: adaptive.triggered`` into
    :class:`~qiskit_addon_hgle.QFIConfig` or
    :class:`~qiskit_addon_hgle.DFOConfig` so the current optimizer call
    is interrupted the iteration after triggering) is the caller's
    responsibility, exactly as demonstrated in the experiment this
    class's docstring and :class:`CELConfig`'s docstring summarize.
    See :class:`CELConfig` for why this is opt-in and not a default:
    the measured effect of retuning-on-trigger was mixed, not a
    consistent improvement.

    Args:
        sampler: Qiskit Sampler primitive.
        ansatz: Parameterized quantum circuit.
        cost_operator: Cost Hamiltonian.
        config: Adaptive configuration (same as ``AdaptiveHGLE``).
        cel_config: CEL tracking configuration. Defaults to
            ``CELConfig()`` (tracking on, triggering off).

    Example:
        >>> cel_cfg = CELConfig(trigger_ratio=2.0)
        >>> adaptive = CELAdaptiveHGLE(sampler, ansatz, cost_op, cel_config=cel_cfg)
        >>> qfi_cfg = QFIConfig(stop_callback=lambda: adaptive.triggered)
        >>> opt = QFITrustRegion(adaptive, n_params=n, config=qfi_cfg)
        >>> result = opt.minimize(x0)
        >>> if adaptive.triggered:
        ...     # caller decides what a "retune" means, e.g. construct a
        ...     # fresh CELAdaptiveHGLE + QFITrustRegion and continue from
        ...     # result.optimal_params
        ...     pass
    """

    def __init__(
        self,
        sampler: BaseSamplerV2,
        ansatz: QuantumCircuit,
        cost_operator: SparsePauliOp,
        config: AdaptiveConfig | None = None,
        cel_config: CELConfig | None = None,
    ):
        super().__init__(sampler, ansatz, cost_operator, config)
        self._cel_config = cel_config or CELConfig()

        self._cel_history: list[float] = []
        self._cel_ema: float | None = None
        self._cel_baseline: float | None = None
        self._cel_n_calls = 0
        self._triggered = False

    def __call__(self, params: NDArray[np.float64]) -> float:
        """Evaluate compressed energy and update CEL tracking."""
        if not self._initialized:
            self._initialize(params)

        evaluation = self._hgle_sampler.evaluate(params)
        self._update_cel(evaluation)
        return evaluation.energy

    def _update_cel(self, evaluation: HGLEEvaluation) -> None:
        """Compute CEL for one real evaluation and update EMA/baseline/trigger."""
        cel = self._compute_cel(evaluation)
        if cel is not None:
            cfg = self._cel_config
            self._cel_history.append(cel)
            self._cel_ema = (
                cel
                if self._cel_ema is None
                else cfg.ema_beta * cel + (1 - cfg.ema_beta) * self._cel_ema
            )
            if self._cel_baseline is None and len(self._cel_history) >= cfg.baseline_calls:
                self._cel_baseline = float(np.mean(self._cel_history[: cfg.baseline_calls]))

            if (
                cfg.trigger_ratio is not None
                and self._cel_baseline is not None
                and self._cel_baseline > 0
                and self._cel_n_calls >= cfg.min_calls_before_trigger
                and self._cel_ema >= cfg.trigger_ratio * self._cel_baseline
            ):
                self._triggered = True

        self._cel_n_calls += 1

    def _compute_cel(self, evaluation: HGLEEvaluation) -> float | None:
        """CEL for one evaluation, or None when there is no raw sample mean
        to compare against (e.g. a surrogate-predicted evaluation) or the
        sampler's interaction structure is unavailable.

        Reconstructs per-bitstring energies the same way HGLESampler itself
        does internally -- via build_higher_order_features/_interactions for
        higher-order (k>2) cost operators, build_ising_features/_edges for
        2-local ones -- so CEL is well-defined for any locality HGLESampler
        supports, not just 2-local Ising Hamiltonians.
        """
        if evaluation.raw_mean_energy is None:
            return None
        sampler = self._hgle_sampler
        if sampler is None:
            return None

        if getattr(sampler, "_is_higher_order", False):
            if getattr(sampler, "_interactions", None) is None:
                return None
            _, energies = build_higher_order_features(
                evaluation.counts, sampler._interactions, sampler._coefficients
            )
        else:
            if getattr(sampler, "_edges", None) is None:
                return None
            _, energies = build_ising_features(
                evaluation.counts, sampler._edges, sampler._coefficients
            )
        if energies.size == 0:
            return None

        e_std = float(np.std(energies))
        scale = max(e_std, self._cel_config.floor)
        return abs(evaluation.energy - evaluation.raw_mean_energy) / scale

    @property
    def cel_config(self) -> CELConfig:
        """CEL tracking configuration."""
        return self._cel_config

    @property
    def cel_history(self) -> list[float]:
        """CEL value from every real evaluation, in call order."""
        return self._cel_history

    @property
    def cel_ema(self) -> float | None:
        """Current EMA of CEL, or None before the first real evaluation."""
        return self._cel_ema

    @property
    def cel_baseline(self) -> float | None:
        """Fixed baseline CEL (mean of the first ``baseline_calls`` real
        evaluations), or None until enough evaluations have been made."""
        return self._cel_baseline

    @property
    def triggered(self) -> bool:
        """True once the CEL EMA has crossed ``trigger_ratio`` times the
        baseline. Always False when ``CELConfig.trigger_ratio`` is None."""
        return self._triggered

    def reset(self) -> None:
        """Reset to uninitialized state, including all CEL tracking state."""
        super().reset()
        self._cel_history = []
        self._cel_ema = None
        self._cel_baseline = None
        self._cel_n_calls = 0


@dataclass
class CELRetuneConfig:
    """Configuration for :func:`run_with_cel_retuning`'s chunked retune loop.

    See :class:`CELConfig`'s docstring for the same mixed-result caveat --
    this controls *how* retuning happens once triggered, not whether
    triggering it is a good idea for a given problem.

    Attributes:
        cel_config: CEL tracking/trigger configuration used to build a
            fresh :class:`CELAdaptiveHGLE` for every chunk.
            ``trigger_ratio`` must be set (not None) for retuning to ever
            actually happen -- with it None, ``run_with_cel_retuning``
            degenerates to a single uninterrupted optimizer run.
        max_retunes: Maximum number of times a chunk may be interrupted by
            a CEL trigger and restarted. Bounds worst-case total cost at
            ``(max_retunes + 1)`` chunks. A chunk that converges or
            exhausts its own iteration budget without triggering ends the
            loop early regardless of this cap.
    """

    cel_config: CELConfig = field(default_factory=CELConfig)
    max_retunes: int = 5


@dataclass
class CELRetuneResult:
    """Result of :func:`run_with_cel_retuning`.

    Attributes:
        optimal_params: Best parameters found, from the final chunk.
        optimal_value: Best objective value found, from the final chunk.
        n_chunks: Number of chunks run (``1`` if no retune ever triggered).
        n_retunes: Number of chunks that ended because CEL triggered
            (always ``n_chunks - 1`` or ``n_chunks`` -- the latter only if
            the last chunk also triggered but ``max_retunes`` was reached).
        converged: Whether the final chunk converged naturally (i.e. the
            overall run did not end merely because ``max_retunes`` was
            exhausted while still triggering).
        chunk_results: Per-chunk :class:`~qiskit_addon_hgle.TrustRegionResult`,
            in order.
    """

    optimal_params: NDArray[np.float64]
    optimal_value: float
    n_chunks: int
    n_retunes: int
    converged: bool
    chunk_results: list[TrustRegionResult]


def run_with_cel_retuning(
    chunk_factory: Callable[[], tuple[CELAdaptiveHGLE, object]],
    x0: NDArray[np.float64],
    retune_config: CELRetuneConfig | None = None,
    *,
    track_history: bool = False,
) -> CELRetuneResult:
    """Run a trust-region optimizer in CEL-monitored, auto-retuned chunks.

    Generalizes the manual chunk-restart loop that :class:`CELAdaptiveHGLE`
    otherwise leaves to the caller (see its docstring) into a single
    library-owned call: each chunk gets a fresh :class:`CELAdaptiveHGLE`
    (so CEL's baseline/EMA/trigger state starts clean, matching what a real
    "retune" means) and a fresh optimizer instance, run from the previous
    chunk's best point; a chunk ends either by converging/exhausting its
    own iteration budget, or by CEL triggering and interrupting it early
    via ``stop_callback`` (see :class:`CELConfig`/:class:`CELRetuneConfig`).
    The next chunk then starts from wherever the previous one stopped.
    Looping continues until a chunk converges without triggering, or
    ``max_retunes`` chunks have triggered.

    This does not itself guarantee a better result than a single
    uninterrupted run -- see :class:`CELConfig`'s docstring for the mixed
    empirical finding that motivated making this opt-in.

    Args:
        chunk_factory: Called with no arguments once per chunk; must
            construct and return a fresh ``(adaptive, optimizer)`` pair --
            a new :class:`CELAdaptiveHGLE` and a new optimizer object
            (e.g. :class:`~qiskit_addon_hgle.QFITrustRegion` or
            :class:`~qiskit_addon_hgle.DFOTrustRegion`) built against that
            same ``adaptive`` instance as its objective, exposing
            ``.minimize(x0, *, track_history=...) -> TrustRegionResult``.
            The optimizer's config must wire
            ``stop_callback=lambda: adaptive.triggered`` for this same
            ``adaptive`` -- this is what gives CEL a real, mid-chunk
            effect rather than only reacting at the chunk's own
            convergence/max_iterations. Both objects must be freshly
            constructed on every call (not reused across chunks), since
            re-running a previously-triggered ``adaptive`` would carry
            over its stale EMA/baseline/trigger state. See
            :class:`CELAdaptiveHGLE`'s docstring ``Example`` for the exact
            wiring.
        x0: Initial parameters for the first chunk.
        retune_config: Retune-loop configuration. Defaults to
            ``CELRetuneConfig()`` -- note its default ``cel_config`` has
            ``trigger_ratio=None``, which disables triggering, so retuning
            must be explicitly opted into by passing a ``CELRetuneConfig``
            with ``cel_config=CELConfig(trigger_ratio=...)`` (and having
            ``chunk_factory`` build each chunk's ``CELAdaptiveHGLE`` with
            that same ``cel_config``).
        track_history: Forwarded to every chunk's ``.minimize()`` call.

    Returns:
        CELRetuneResult aggregating the final point/value and every
        chunk's individual result.

    Example:
        >>> retune_cfg = CELRetuneConfig(cel_config=CELConfig(trigger_ratio=2.0))
        >>> def make_chunk():
        ...     adaptive = CELAdaptiveHGLE(sampler, ansatz, cost_op,
        ...                                 cel_config=retune_cfg.cel_config)
        ...     qfi_cfg = QFIConfig(max_iterations=8, gp_surrogate=True,
        ...                          stop_callback=lambda: adaptive.triggered)
        ...     opt = QFITrustRegion(adaptive, n_params=n, config=qfi_cfg, ansatz=ansatz)
        ...     return adaptive, opt
        >>> result = run_with_cel_retuning(make_chunk, x0, retune_cfg)
    """
    cfg = retune_config or CELRetuneConfig()

    x_cur = np.asarray(x0, dtype=np.float64)
    chunk_results: list[TrustRegionResult] = []
    n_retunes = 0

    while True:
        adaptive, optimizer = chunk_factory()
        chunk_result = optimizer.minimize(x_cur, track_history=track_history)
        chunk_results.append(chunk_result)

        x_cur = chunk_result.optimal_params
        triggered = bool(adaptive.triggered)

        if triggered:
            n_retunes += 1

        # A chunk that both converged and triggered is a race decided by
        # qfi_tr()/dfo_tr()'s own check ordering (stop_callback is polled
        # at the top of each outer iteration, convergence at the bottom of
        # the previous one) -- treat it as a trigger, since another chunk
        # costs nothing but a fresh CELAdaptiveHGLE/optimizer construction
        # and lets CEL settle again on a clean baseline.
        if not triggered:
            return CELRetuneResult(
                optimal_params=chunk_result.optimal_params,
                optimal_value=chunk_result.optimal_value,
                n_chunks=len(chunk_results),
                n_retunes=n_retunes,
                converged=chunk_result.converged,
                chunk_results=chunk_results,
            )

        if n_retunes >= cfg.max_retunes:
            return CELRetuneResult(
                optimal_params=chunk_result.optimal_params,
                optimal_value=chunk_result.optimal_value,
                n_chunks=len(chunk_results),
                n_retunes=n_retunes,
                converged=False,
                chunk_results=chunk_results,
            )
