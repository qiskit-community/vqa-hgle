"""CSS-based weight policy from theoretical framework.

Implements the Composite Strategy Score formula:
    CSS_i = CQS_i^(1-EES) * VRS_i^EES * BDS_i^λ * exp(λ·1[LSS<τ]·(1-CQS_i))
    weights = softmax(CSS / τ)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ..scorers import BDSScorer, CQSScorer, EESScorer, LSSScorer, VRSScorer
from ..scorers.base import DiagnosticScorer
from .base import PolicyInput, PolicyOutput
from .modifiers import EMASmoothing, StagnationShift, WeightModifier

if TYPE_CHECKING:
    pass


@dataclass
class CSSWeightPolicy:
    """CSS-based weight policy from theoretical framework.

    Implements the theory-aligned CSS formula for computing adaptive
    weights in multi-fidelity compression:

        CSS_i = CQS_i^(1-EES) * VRS_i^EES * BDS_i^λ_bds * exp(λ·1[LSS<τ]·(1-CQS_i))

    where:
    - CQS: Compression Quality Score (1 - κ_r)
    - VRS: Variance Reduction Score (σ_D² / σ_i²)
    - BDS: Bias Detection Score (deviation from direct)
    - EES: Exploration-Exploitation Score (optimization phase)
    - LSS: Landscape Smoothness Score (gradient consistency)

    Weights are computed via softmax:
        α_i = exp(CSS_i / τ) / Σ exp(CSS_j / τ)

    Reference: Section 6 of adaptive_compression_theory document.

    Args:
        tau_css: Temperature for softmax weight computation.
            Higher values produce more uniform weights. Default: 1.0.
        tau_lss: LSS threshold separating rugged from smooth. Default: 1.0.
        lambda_lss: Strength of rugged landscape penalty. Default: 1.0.
        lambda_bds: Strength of bias penalty. Default: 1.0.
        weight_bounds: (min, max) bounds to prevent extreme weights.
            Default: (0.05, 0.8).
        scorers: List of diagnostic scorers. If None, uses default set.
        modifiers: List of weight modifiers. If None, uses EMA smoothing.
        enable_bds: Whether to include BDS in scorers. Default: False.
        enable_lss: Whether to include LSS in scorers. Default: False.
        enable_stagnation: Whether to include stagnation modifier. Default: False.

    Example:
        >>> policy = CSSWeightPolicy(tau_css=1.0, enable_bds=True)
        >>> output = policy.update(policy_input)
        >>> weights = output.weights  # {"svd": 0.5, "parity": 0.3, "direct": 0.2}
    """

    tau_css: float = 1.0
    tau_lss: float = 1.0
    lambda_lss: float = 1.0
    lambda_bds: float = 1.0
    weight_bounds: tuple[float, float] = (0.05, 0.8)

    # Optional feature flags (for backward compatibility)
    enable_bds: bool = False
    enable_lss: bool = False
    enable_stagnation: bool = False

    # Configurable components (initialized in __post_init__)
    scorers: list[DiagnosticScorer] | None = None
    modifiers: list[WeightModifier] | None = None

    # VRS-specific settings
    vrs_warmup: int = 15
    vrs_cap: float = 5.0

    # EMA smoothing settings
    ema_alpha: float = 0.3

    def __post_init__(self) -> None:
        """Initialize scorers and modifiers based on configuration."""
        if self.scorers is None:
            self.scorers = self._build_default_scorers()
        if self.modifiers is None:
            self.modifiers = self._build_default_modifiers()

    def _build_default_scorers(self) -> list[DiagnosticScorer]:
        """Build default scorer list based on feature flags."""
        scorers: list[DiagnosticScorer] = [
            CQSScorer(),
            VRSScorer(warmup=self.vrs_warmup, cap=self.vrs_cap),
            EESScorer(steepness=5.0),
        ]

        if self.enable_bds:
            scorers.append(BDSScorer(warmup=5, threshold=0.2))

        if self.enable_lss:
            scorers.append(LSSScorer(window_size=10))

        return scorers

    def _build_default_modifiers(self) -> list[WeightModifier]:
        """Build default modifier list based on feature flags."""
        modifiers: list[WeightModifier] = [
            EMASmoothing(alpha=self.ema_alpha),
        ]

        if self.enable_stagnation:
            modifiers.append(StagnationShift(threshold=0.01, adaptation_rate=0.3))

        return modifiers

    def update(self, inp: PolicyInput) -> PolicyOutput:
        """Compute weights from CSS formula.

        Args:
            inp: PolicyInput with energies, kappas, and context.

        Returns:
            PolicyOutput with weights and all diagnostic scores.
        """
        # 1. Compute all diagnostic scores
        scores: dict[str, float] = {}
        for scorer in self.scorers or []:
            scores.update(scorer.compute(inp))

        # 2. Compute CSS for each strategy
        css = self._compute_css(inp, scores)

        # 3. Convert to weights via softmax
        weights = self._softmax_weights(css)

        # 4. Apply modifiers
        for modifier in self.modifiers or []:
            weights = modifier.apply(weights, inp, scores)

        # 5. Add CSS scores to diagnostics
        for name, css_val in css.items():
            scores[f"css_{name}"] = css_val

        return PolicyOutput(weights=weights, diagnostics=scores)

    def _compute_css(
        self, inp: PolicyInput, scores: dict[str, float]
    ) -> dict[str, float]:
        """Compute CSS for each strategy.

        CSS_i = CQS_i^(1-EES) * VRS_i^EES * BDS_i^λ_bds * exp(λ·1[LSS<τ]·(1-CQS_i))
        """
        ees = scores.get("ees", 0.5)
        lss = scores.get("lss", 1.0)

        # Rugged landscape indicator
        rugged = 1.0 if lss < self.tau_lss else 0.0

        result = {}
        for name in inp.strategy_names:
            cqs = max(1e-10, min(1.0, scores.get(f"cqs_{name}", 1.0)))
            vrs = max(1e-10, scores.get(f"vrs_{name}", 1.0))
            bds = max(1e-10, min(1.0, scores.get(f"bds_{name}", 1.0)))

            # CSS formula
            cqs_term = cqs ** (1.0 - ees)
            vrs_term = vrs**ees
            bds_term = bds**self.lambda_bds
            lss_term = np.exp(self.lambda_lss * rugged * (1.0 - cqs))

            result[name] = float(cqs_term * vrs_term * bds_term * lss_term)

        return result

    def _softmax_weights(self, css: dict[str, float]) -> dict[str, float]:
        """Convert CSS scores to normalized weights via softmax."""
        names = list(css.keys())
        values = np.array([css[n] for n in names])

        # Softmax with temperature
        values_shifted = values - np.max(values)  # Numerical stability
        exp_values = np.exp(values_shifted / self.tau_css)
        weights = exp_values / np.sum(exp_values)

        # Clamp to bounds
        alpha_min, alpha_max = self.weight_bounds
        weights = np.clip(weights, alpha_min, alpha_max)

        # Re-normalize
        weights = weights / np.sum(weights)

        return {name: float(w) for name, w in zip(names, weights)}

    def reset(self) -> None:
        """Reset all scorers and modifiers for new optimization run."""
        for scorer in self.scorers or []:
            scorer.reset()
        for modifier in self.modifiers or []:
            modifier.reset()

    @classmethod
    def from_legacy_params(
        cls,
        *,
        initial_weights: tuple[float, float, float] = (0.5, 0.3, 0.2),
        weight_bounds: tuple[float, float] = (0.05, 0.8),
        tau_css: float = 1.0,
        lambda_lss: float = 1.0,
        tau_lss: float = 1.0,
        vrs_cap: float = 5.0,
        ema_alpha: float = 0.3,
        warmup_iterations: int = 15,
        enable_bias_detection: bool = False,
        enable_dynamic_lss: bool = False,
        enable_stagnation_detection: bool = False,
        **kwargs,
    ) -> "CSSWeightPolicy":
        """Create CSSWeightPolicy from legacy AdaptiveMultiFidelityCompression params.

        This factory method provides backward compatibility with the old
        parameter names from AdaptiveMultiFidelityCompression.

        Args:
            initial_weights: Ignored (handled by compression class).
            weight_bounds: (min, max) weight bounds.
            tau_css: Softmax temperature.
            lambda_lss: LSS penalty strength.
            tau_lss: LSS threshold.
            vrs_cap: Maximum VRS value.
            ema_alpha: EMA smoothing factor.
            warmup_iterations: VRS warmup iterations.
            enable_bias_detection: Whether to include BDS scorer.
            enable_dynamic_lss: Whether to include LSS scorer.
            enable_stagnation_detection: Whether to include stagnation modifier.
            **kwargs: Ignored extra parameters.

        Returns:
            Configured CSSWeightPolicy instance.
        """
        return cls(
            tau_css=tau_css,
            tau_lss=tau_lss,
            lambda_lss=lambda_lss,
            weight_bounds=weight_bounds,
            vrs_warmup=warmup_iterations,
            vrs_cap=vrs_cap,
            ema_alpha=ema_alpha,
            enable_bds=enable_bias_detection,
            enable_lss=enable_dynamic_lss,
            enable_stagnation=enable_stagnation_detection,
        )
