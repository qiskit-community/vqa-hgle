"""Diagnostic scores for adaptive multi-fidelity compression.

This module implements the diagnostic scores from the theoretical framework
for adaptive strategy selection:

- CQS (Compression Quality Score): Measures fidelity of compression (1 - κ_r)
- VRS (Variance Reduction Score): Ratio of direct variance to strategy variance
- LSS (Landscape Smoothness Score): Gradient consistency metric
- EES (Exploration-Exploitation Score): Optimization phase indicator
- CSS (Composite Strategy Score): Combined score for weight computation

These scores are used to dynamically adapt the weights in the affine
combination E_aff = α₁·E_SVD + α₂·E_PB + α₃·E_D.
"""

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class MultiFidelityDiagnostics:
    """Diagnostic scores for adaptive multi-fidelity compression.

    Contains all diagnostic scores and computed weights for the three
    strategies: SVD (LeverageCompression), Parity-Basis, and Direct.

    Attributes:
        cqs_svd: Compression Quality Score for SVD strategy (1 - κ_r).
        cqs_pb: CQS for Parity-Basis (1.0 at exact rank).
        cqs_d: CQS for Direct (always 1.0, no compression).
        vrs_svd: Variance Reduction Score for SVD (σ_D² / σ_SVD²).
        vrs_pb: VRS for Parity-Basis.
        vrs_d: VRS for Direct (always 1.0 by definition).
        bds_svd: Bias Detection Score for SVD (1 - |E_SVD - E_D| / scale).
        bds_pb: BDS for Parity-Basis.
        bds_d: BDS for Direct (always 1.0, no bias by definition).
        lss: Landscape Smoothness Score (gradient consistency).
        ees: Exploration-Exploitation Score (optimization phase).
        css_svd: Composite Strategy Score for SVD.
        css_pb: CSS for Parity-Basis.
        css_d: CSS for Direct.
        weights: Normalized weights (α_SVD, α_PB, α_D).
        iteration: Iteration at which these diagnostics were computed.
        gai_svd_pb: Gradient Agreement Index between SVD and PB (optional).
        gai_svd_d: Gradient Agreement Index between SVD and Direct (optional).
        gai_pb_d: Gradient Agreement Index between PB and Direct (optional).
        stagnation_indicator: Whether optimization is stagnating (optional).
        energy_improvement_rate: Recent energy improvement rate (optional).
    """

    cqs_svd: float
    cqs_pb: float
    cqs_d: float
    vrs_svd: float
    vrs_pb: float
    vrs_d: float
    lss: float
    ees: float
    css_svd: float
    css_pb: float
    css_d: float
    weights: tuple[float, float, float]
    iteration: int = 0
    bds_svd: float | None = None
    bds_pb: float | None = None
    bds_d: float | None = None
    gai_svd_pb: float | None = None
    gai_svd_d: float | None = None
    gai_pb_d: float | None = None
    stagnation_indicator: bool = False
    energy_improvement_rate: float | None = None


def compute_cqs(kappa_r: float) -> float:
    """Compute Compression Quality Score.

    CQS = 1 - κ_r

    CQS measures the fidelity of compression. A value of 1.0 means perfect
    compression (no information loss), while 0.0 means complete loss.

    Args:
        kappa_r: Residual fraction from compression (in [0, 1]).

    Returns:
        Compression Quality Score in [0, 1].

    Example:
        >>> compute_cqs(0.1)  # 10% residual
        0.9
        >>> compute_cqs(0.0)  # Perfect compression
        1.0
    """
    return 1.0 - float(kappa_r)


def compute_vrs(
    sigma_d_sq: float,
    sigma_i_sq: float,
    eps: float = 1e-10,
) -> float:
    """Compute Variance Reduction Score.

    VRS_i = σ_D² / σ_i²

    VRS measures how much a strategy reduces variance compared to direct
    estimation. A value > 1 indicates variance reduction.

    Args:
        sigma_d_sq: Variance of direct estimation.
        sigma_i_sq: Variance of strategy i.
        eps: Small constant to prevent division by zero.

    Returns:
        Variance Reduction Score (≥ 0, typically ≥ 1 for compressed strategies).

    Example:
        >>> compute_vrs(1.0, 0.5)  # 2x variance reduction
        2.0
        >>> compute_vrs(1.0, 1.0)  # No reduction
        1.0
    """
    return float(sigma_d_sq / (sigma_i_sq + eps))


def estimate_variance_bootstrap(
    energies: NDArray[np.float64],
    weights: NDArray[np.float64],
    n_bootstrap: int = 50,
    seed: int | None = None,
) -> float:
    """Estimate energy variance via bootstrap resampling.

    Performs bootstrap resampling to estimate the variance of the
    weighted energy estimate.

    Args:
        energies: Energy values for each sample.
        weights: Sample weights (should sum to 1).
        n_bootstrap: Number of bootstrap iterations.
        seed: Random seed for reproducibility.

    Returns:
        Estimated variance of the weighted mean energy.
    """
    if len(energies) == 0:
        return 0.0

    rng = np.random.default_rng(seed)
    n_samples = len(energies)

    bootstrap_means = np.zeros(n_bootstrap)
    for i in range(n_bootstrap):
        indices = rng.choice(n_samples, size=n_samples, replace=True)
        resampled_energies = energies[indices]
        resampled_weights = weights[indices]
        resampled_weights = resampled_weights / (np.sum(resampled_weights) + 1e-10)
        bootstrap_means[i] = np.dot(resampled_weights, resampled_energies)

    return float(np.var(bootstrap_means))


def estimate_variance_rolling(
    energy_history: Sequence[float],
    window_size: int = 10,
) -> float:
    """Estimate energy variance from rolling history.

    Uses a rolling window of recent energy evaluations to estimate
    variance without additional computation.

    Args:
        energy_history: List of recent energy values.
        window_size: Number of recent values to consider.

    Returns:
        Estimated variance from rolling window.
    """
    if len(energy_history) < 2:
        return 1.0  # Default high variance when insufficient data

    recent = list(energy_history)[-window_size:]
    return float(np.var(recent))


def compute_lss(
    gradient_samples: Sequence[NDArray[np.float64]],
    eps: float = 1e-10,
) -> float:
    """Compute Landscape Smoothness Score from gradient samples.

    LSS = ||ḡ|| / std(||g_i||)

    High LSS indicates a smooth landscape (consistent gradient direction);
    low LSS indicates a rugged landscape (highly variable gradients).

    Args:
        gradient_samples: List of gradient vectors at nearby points.
        eps: Small constant to prevent division by zero.

    Returns:
        Landscape Smoothness Score (≥ 0).

    Example:
        >>> # Smooth landscape - consistent gradients
        >>> grads = [np.array([1, 0]), np.array([1.1, 0.1]), np.array([0.9, -0.1])]
        >>> compute_lss(grads)  # High LSS
        >>> # Rugged landscape - inconsistent gradients
        >>> grads = [np.array([1, 0]), np.array([-1, 0]), np.array([0, 1])]
        >>> compute_lss(grads)  # Low LSS
    """
    if len(gradient_samples) < 2:
        return 1.0  # Default to smooth when insufficient data

    gradients = [np.asarray(g) for g in gradient_samples]

    # Mean gradient
    g_mean = np.mean(gradients, axis=0)
    g_mean_norm = np.linalg.norm(g_mean)

    # Standard deviation of gradient norms
    g_norms = [np.linalg.norm(g) for g in gradients]
    g_norms_std = np.std(g_norms)

    return float(g_mean_norm / (g_norms_std + eps))


def compute_ees(
    iteration: int,
    total_budget: int,
    current_energy: float | None = None,
    best_energy: float | None = None,
    initial_energy_gap: float | None = None,
    steepness: float = 5.0,
) -> float:
    """Compute Exploration-Exploitation Score.

    EES = σ(steepness * (0.5 - progress))

    where progress = iteration / total_budget.

    EES ≈ 1 during exploration (early optimization)
    EES ≈ 0 during exploitation (late optimization)

    Optionally incorporates energy progress:
    EES = σ(steepness * ((E_current - E_best)/ΔE_0 - t/T))

    Args:
        iteration: Current iteration number.
        total_budget: Total planned iterations.
        current_energy: Current energy value (optional).
        best_energy: Best energy seen so far (optional).
        initial_energy_gap: Initial energy range for normalization (optional).
        steepness: Sigmoid steepness parameter (default: 5.0).

    Returns:
        Exploration-Exploitation Score in (0, 1).

    Example:
        >>> compute_ees(0, 100)    # Start: exploration
        0.9933...
        >>> compute_ees(50, 100)   # Middle: transition
        0.5
        >>> compute_ees(100, 100)  # End: exploitation
        0.0067...
    """
    if total_budget <= 0:
        return 0.5  # Default to balanced

    progress = iteration / total_budget

    # Basic version: purely iteration-based
    if current_energy is None or best_energy is None or initial_energy_gap is None:
        x = steepness * (0.5 - progress)
    else:
        # Advanced version: incorporate energy progress
        if initial_energy_gap < 1e-10:
            energy_progress = 0.0
        else:
            energy_progress = (current_energy - best_energy) / initial_energy_gap
        x = steepness * (energy_progress - progress)

    # Sigmoid
    return float(1.0 / (1.0 + np.exp(-x)))


def compute_css(
    cqs: float,
    vrs: float,
    ees: float,
    lss: float,
    tau_lss: float = 1.0,
    lambda_lss: float = 1.0,
) -> float:
    """Compute Composite Strategy Score.

    CSS_i = CQS_i^(1-EES) * VRS_i^EES * exp(λ * 1[LSS < τ] * (1 - CQS_i))

    The CSS formula balances:
    - CQS: Compression quality (important during exploitation, EES ≈ 0)
    - VRS: Variance reduction (important during exploration, EES ≈ 1)
    - LSS penalty: Boosts high-CQS strategies when landscape is rugged

    Args:
        cqs: Compression Quality Score for this strategy.
        vrs: Variance Reduction Score for this strategy.
        ees: Exploration-Exploitation Score (shared across strategies).
        lss: Landscape Smoothness Score (shared across strategies).
        tau_lss: LSS threshold separating rugged from smooth landscapes.
        lambda_lss: Strength of the rugged landscape penalty.

    Returns:
        Composite Strategy Score (> 0).

    Example:
        >>> # Early exploration (EES=0.8): VRS dominates
        >>> compute_css(cqs=0.9, vrs=2.0, ees=0.8, lss=1.5)
        >>> # Late exploitation (EES=0.2): CQS dominates
        >>> compute_css(cqs=0.9, vrs=2.0, ees=0.2, lss=1.5)
    """
    # Ensure valid inputs
    cqs = max(1e-10, min(1.0, cqs))
    vrs = max(1e-10, vrs)
    ees = max(0.0, min(1.0, ees))

    # Core CSS formula
    cqs_term = cqs ** (1.0 - ees)
    vrs_term = vrs ** ees

    # Rugged landscape penalty (boosts high-CQS when landscape is rugged)
    rugged = 1.0 if lss < tau_lss else 0.0
    lss_term = np.exp(lambda_lss * rugged * (1.0 - cqs))

    return float(cqs_term * vrs_term * lss_term)


def compute_weights_from_css(
    css_values: tuple[float, float, float],
    tau: float = 1.0,
    bounds: tuple[float, float] = (0.05, 0.8),
) -> tuple[float, float, float]:
    """Convert CSS scores to normalized weights via softmax.

    α_i = exp(CSS_i / τ) / Σ exp(CSS_j / τ)

    Weights are clamped to [α_min, α_max] and re-normalized.

    Args:
        css_values: Tuple of (CSS_SVD, CSS_PB, CSS_D).
        tau: Temperature parameter for softmax (higher = more uniform).
        bounds: (α_min, α_max) weight bounds to prevent extreme allocations.

    Returns:
        Tuple of normalized weights (α_SVD, α_PB, α_D) summing to 1.

    Example:
        >>> compute_weights_from_css((2.0, 1.0, 1.0), tau=1.0)
        (0.576..., 0.212..., 0.212...)
    """
    css = np.array(css_values)
    alpha_min, alpha_max = bounds

    # Softmax with temperature
    css_shifted = css - np.max(css)  # Numerical stability
    exp_css = np.exp(css_shifted / tau)
    weights = exp_css / np.sum(exp_css)

    # Clamp to bounds
    weights = np.clip(weights, alpha_min, alpha_max)

    # Re-normalize
    weights = weights / np.sum(weights)

    return tuple(float(w) for w in weights)


def compute_gai(
    grad_i: NDArray[np.float64],
    grad_j: NDArray[np.float64],
    eps: float = 1e-10,
) -> float:
    """Compute Gradient Agreement Index between two strategies.

    GAI_ij = (∇Ê_i · ∇Ê_j) / (||∇Ê_i|| ||∇Ê_j||)

    Values near 1 indicate agreement (gradients point same direction);
    values near 0 or negative indicate disagreement (rugged landscape).

    Args:
        grad_i: Gradient estimate from strategy i.
        grad_j: Gradient estimate from strategy j.
        eps: Small constant to prevent division by zero.

    Returns:
        Gradient Agreement Index in [-1, 1].

    Example:
        >>> g1 = np.array([1.0, 0.0])
        >>> g2 = np.array([0.9, 0.1])
        >>> compute_gai(g1, g2)  # High agreement
        0.994...
        >>> g3 = np.array([-1.0, 0.0])
        >>> compute_gai(g1, g3)  # Opposite directions
        -1.0
    """
    grad_i = np.asarray(grad_i)
    grad_j = np.asarray(grad_j)

    norm_i = np.linalg.norm(grad_i)
    norm_j = np.linalg.norm(grad_j)

    if norm_i < eps or norm_j < eps:
        return 1.0  # Default to agreement when gradients are near zero

    dot_product = np.dot(grad_i, grad_j)
    return float(dot_product / (norm_i * norm_j))


def compute_mean_gai(
    grad_svd: NDArray[np.float64],
    grad_pb: NDArray[np.float64],
    grad_d: NDArray[np.float64],
) -> tuple[float, float, float, float]:
    """Compute pairwise GAI and mean GAI for SVD strategy.

    Args:
        grad_svd: Gradient from SVD strategy.
        grad_pb: Gradient from Parity-Basis strategy.
        grad_d: Gradient from Direct strategy.

    Returns:
        Tuple of (GAI_svd_pb, GAI_svd_d, GAI_pb_d, mean_GAI_svd).
        mean_GAI_svd is the minimum GAI involving SVD (conservative estimate).
    """
    gai_svd_pb = compute_gai(grad_svd, grad_pb)
    gai_svd_d = compute_gai(grad_svd, grad_d)
    gai_pb_d = compute_gai(grad_pb, grad_d)

    # Mean GAI for SVD is the minimum (most disagreement)
    mean_gai_svd = min(gai_svd_pb, gai_svd_d)

    return gai_svd_pb, gai_svd_d, gai_pb_d, mean_gai_svd


def compute_energy_improvement_rate(
    energy_history: Sequence[float],
    window_size: int = 10,
) -> float:
    """Compute Energy Improvement Rate (EIR) from recent history.

    EIR = (E_old - E_new) / |E_old|

    Positive EIR indicates improvement (energy decreasing).
    Near-zero or negative EIR indicates stagnation.

    Args:
        energy_history: List of energy values (oldest to newest).
        window_size: Number of iterations to consider.

    Returns:
        Energy improvement rate (positive = improving).
    """
    if len(energy_history) < 2:
        return 1.0  # Assume improving when insufficient data

    recent = list(energy_history)[-window_size:]
    if len(recent) < 2:
        return 1.0

    e_old = recent[0]
    e_new = recent[-1]

    # Avoid division by zero
    if abs(e_old) < 1e-10:
        return float(e_old - e_new)  # Just the difference

    return float((e_old - e_new) / abs(e_old))


def compute_stagnation_indicator(
    energy_history: Sequence[float],
    window_size: int = 10,
    stagnation_threshold: float = 0.01,
) -> tuple[bool, float]:
    """Detect optimization stagnation.

    Stagnation is detected when the Energy Improvement Rate (EIR) falls
    below a threshold over a window of iterations.

    Args:
        energy_history: List of energy values (oldest to newest).
        window_size: Number of iterations to consider.
        stagnation_threshold: EIR threshold below which stagnation is detected.

    Returns:
        Tuple of (is_stagnating, eir).

    Example:
        >>> history = [-1.0, -1.01, -1.02, -1.02, -1.02, -1.02]
        >>> compute_stagnation_indicator(history)
        (True, 0.02)  # Stagnating, only 2% improvement
    """
    eir = compute_energy_improvement_rate(energy_history, window_size)
    is_stagnating = eir < stagnation_threshold
    return is_stagnating, eir


def apply_stagnation_shift(
    current_weights: tuple[float, float, float],
    is_stagnating: bool,
    adaptation_rate: float = 0.3,
    exploration_weights: tuple[float, float, float] = (0.7, 0.2, 0.1),
) -> tuple[float, float, float]:
    """Apply exploration shift when stagnation is detected.

    Upon detecting stagnation, shift weights toward exploration:
        α_new = (1 - η) * α_current + η * α_explore

    where α_explore emphasizes SVD smoothing.

    Args:
        current_weights: Current weights (α_SVD, α_PB, α_D).
        is_stagnating: Whether stagnation is detected.
        adaptation_rate: Rate of shift toward exploration (η).
        exploration_weights: Target weights for exploration phase.

    Returns:
        New weights, potentially shifted toward exploration.
    """
    if not is_stagnating:
        return current_weights

    current = np.array(current_weights)
    explore = np.array(exploration_weights)

    new_weights = (1 - adaptation_rate) * current + adaptation_rate * explore

    # Re-normalize to ensure sum = 1
    new_weights = new_weights / np.sum(new_weights)

    return tuple(float(w) for w in new_weights)


def compute_lss_from_energy_history(
    energy_history: Sequence[float],
    window_size: int = 10,
    eps: float = 1e-10,
) -> float:
    """Estimate LSS from energy history (approximate).

    When gradient samples are not available, LSS can be approximated
    from energy variation. High energy variance relative to trend
    indicates a rugged landscape.

    LSS_approx = |ΔE_trend| / std(E_residuals)

    Args:
        energy_history: List of energy values.
        window_size: Number of recent values to consider.
        eps: Small constant to prevent division by zero.

    Returns:
        Approximate LSS (higher = smoother landscape).
    """
    if len(energy_history) < 3:
        return 1.0  # Default to smooth

    recent = np.array(list(energy_history)[-window_size:])
    n = len(recent)

    # Fit linear trend
    x = np.arange(n)
    slope = np.polyfit(x, recent, 1)[0]
    trend = slope * x + np.mean(recent)

    # Compute residuals
    residuals = recent - trend
    residual_std = np.std(residuals)

    # LSS = trend magnitude / residual noise
    trend_magnitude = abs(slope * n)

    return float(trend_magnitude / (residual_std + eps))


def compute_bds(
    E_svd: float,
    E_pb: float,
    E_d: float,
    energy_scale: float | None = None,
    eps: float = 1e-10,
) -> tuple[float, float, float]:
    """Compute Bias Detection Scores for each compression strategy.

    BDS measures the systematic deviation of compressed estimates from the
    direct (unbiased) estimate. Unlike CQS which measures variance captured,
    BDS detects when compression introduces systematic bias that may not
    affect variance but distorts the energy landscape.

    BDS_i = 1 - |E_i - E_D| / scale

    where scale is the energy range (auto-computed if not provided).

    BDS near 1.0 indicates low bias (estimate agrees with direct).
    BDS near 0.0 indicates high bias (significant systematic deviation).

    This is particularly important for irregular topologies (e.g., Heavy Hex)
    where SVD can capture variance well (high CQS) but still introduce
    systematic bias because principal components don't align with the
    true energy gradients.

    Args:
        E_svd: Energy estimate from SVD compression.
        E_pb: Energy estimate from Parity-Basis compression.
        E_d: Energy estimate from Direct (ground truth).
        energy_scale: Scale for normalization. If None, uses max deviation.
        eps: Small constant to prevent division by zero.

    Returns:
        Tuple of (BDS_SVD, BDS_PB, BDS_D) where BDS_D is always 1.0.

    Example:
        >>> # Low bias case - estimates agree
        >>> compute_bds(-5.0, -4.9, -5.1)
        (0.95, 0.90, 1.0)
        >>> # High bias case - SVD significantly off
        >>> compute_bds(-3.0, -4.8, -5.0)
        (0.0, 0.90, 1.0)
    """
    # Compute deviations from direct estimate
    dev_svd = abs(E_svd - E_d)
    dev_pb = abs(E_pb - E_d)

    # Auto-compute scale if not provided
    if energy_scale is None or energy_scale < eps:
        # Use maximum deviation as scale, with minimum floor
        energy_scale = max(dev_svd, dev_pb, abs(E_d) * 0.1, eps)

    # Compute BDS (higher = lower bias)
    bds_svd = max(0.0, 1.0 - dev_svd / energy_scale)
    bds_pb = max(0.0, 1.0 - dev_pb / energy_scale)
    bds_d = 1.0  # Direct has no bias by definition

    return bds_svd, bds_pb, bds_d


def compute_bds_rolling(
    energy_history_svd: Sequence[float],
    energy_history_pb: Sequence[float],
    energy_history_d: Sequence[float],
    window_size: int = 10,
    bias_threshold: float = 0.2,
    eps: float = 1e-10,
) -> tuple[float, float, float]:
    """Compute rolling Bias Detection Scores from energy histories.

    Uses a rolling window to detect systematic bias that persists across
    multiple iterations. This is more robust than single-point BDS because
    it distinguishes systematic bias from random fluctuations.

    The key insight is to compare the systematic deviation against the
    energy scale, not just the variance. A deviation of 0.5 when energies
    are around -5.0 is a 10% bias, which is acceptable. A deviation of 2.0
    when energies are around -5.0 is a 40% bias, which is problematic.

    Rolling BDS = 1 - |mean(E_i - E_D)| / (bias_threshold * |mean(E_D)|)

    The bias_threshold parameter (default 0.2 = 20%) defines what fraction
    of the energy magnitude constitutes "significant" bias.

    Args:
        energy_history_svd: List of SVD energy estimates.
        energy_history_pb: List of Parity-Basis energy estimates.
        energy_history_d: List of Direct energy estimates.
        window_size: Number of recent values to consider.
        bias_threshold: Fraction of energy magnitude that constitutes
            significant bias. Default 0.2 means 20% deviation triggers
            BDS=0. Higher values are more lenient.
        eps: Small constant to prevent division by zero.

    Returns:
        Tuple of (BDS_SVD, BDS_PB, BDS_D) where BDS_D is always 1.0.

    Example:
        >>> # Systematic bias in SVD (40% of energy magnitude)
        >>> svd = [-3.0, -3.1, -2.9, -3.0, -3.1]  # mean = -3.0
        >>> pb = [-4.8, -4.9, -4.7, -4.8, -4.9]   # mean = -4.8
        >>> d = [-5.0, -5.1, -4.9, -5.0, -5.1]    # mean = -5.0
        >>> compute_bds_rolling(svd, pb, d, bias_threshold=0.2)
        (0.0, 0.8, 1.0)  # SVD has 40% bias (2.0/5.0), PB has 4% bias
    """
    if len(energy_history_d) < 2:
        return 1.0, 1.0, 1.0  # Default to no bias when insufficient data

    # Get recent windows
    recent_svd = np.array(list(energy_history_svd)[-window_size:])
    recent_pb = np.array(list(energy_history_pb)[-window_size:])
    recent_d = np.array(list(energy_history_d)[-window_size:])

    # Ensure same length
    min_len = min(len(recent_svd), len(recent_pb), len(recent_d))
    if min_len < 2:
        return 1.0, 1.0, 1.0

    recent_svd = recent_svd[-min_len:]
    recent_pb = recent_pb[-min_len:]
    recent_d = recent_d[-min_len:]

    # Compute mean deviations (systematic bias)
    mean_dev_svd = np.mean(recent_svd - recent_d)
    mean_dev_pb = np.mean(recent_pb - recent_d)
    mean_d = np.mean(recent_d)

    # Scale is a fraction of the energy magnitude
    # This makes BDS sensitive to relative bias, not absolute deviation
    scale = max(bias_threshold * abs(mean_d), eps)

    # BDS = 1 - |mean_deviation| / scale, clamped to [0, 1]
    # BDS = 1.0 when deviation = 0
    # BDS = 0.0 when deviation >= bias_threshold * |mean_E_D|
    bds_svd = max(0.0, min(1.0, 1.0 - abs(mean_dev_svd) / scale))
    bds_pb = max(0.0, min(1.0, 1.0 - abs(mean_dev_pb) / scale))
    bds_d = 1.0

    return bds_svd, bds_pb, bds_d


def compute_css_with_bds(
    cqs: float,
    vrs: float,
    bds: float,
    ees: float,
    lss: float,
    tau_lss: float = 1.0,
    lambda_lss: float = 1.0,
    lambda_bds: float = 1.0,
) -> float:
    """Compute Composite Strategy Score incorporating Bias Detection.

    Extended CSS formula:
    CSS_i = CQS_i^(1-EES) * VRS_i^EES * BDS_i^λ_bds * exp(λ * 1[LSS < τ] * (1 - CQS_i))

    The BDS term penalizes strategies with systematic bias, regardless of
    their variance reduction capability. This prevents the optimizer from
    being misled by smooth but biased surrogate landscapes.

    Args:
        cqs: Compression Quality Score for this strategy.
        vrs: Variance Reduction Score for this strategy.
        bds: Bias Detection Score for this strategy.
        ees: Exploration-Exploitation Score (shared across strategies).
        lss: Landscape Smoothness Score (shared across strategies).
        tau_lss: LSS threshold separating rugged from smooth landscapes.
        lambda_lss: Strength of the rugged landscape penalty.
        lambda_bds: Strength of the bias penalty (default 1.0).

    Returns:
        Composite Strategy Score (> 0).

    Example:
        >>> # High CQS/VRS but low BDS - bias penalty kicks in
        >>> compute_css_with_bds(cqs=0.9, vrs=2.0, bds=0.3, ees=0.5, lss=1.5)
        >>> # vs without BDS penalty
        >>> compute_css(cqs=0.9, vrs=2.0, ees=0.5, lss=1.5)
    """
    # Ensure valid inputs
    cqs = max(1e-10, min(1.0, cqs))
    vrs = max(1e-10, vrs)
    bds = max(1e-10, min(1.0, bds))
    ees = max(0.0, min(1.0, ees))

    # Core CSS formula with BDS
    cqs_term = cqs ** (1.0 - ees)
    vrs_term = vrs ** ees
    bds_term = bds ** lambda_bds  # Bias penalty

    # Rugged landscape penalty (boosts high-CQS when landscape is rugged)
    rugged = 1.0 if lss < tau_lss else 0.0
    lss_term = np.exp(lambda_lss * rugged * (1.0 - cqs))

    return float(cqs_term * vrs_term * bds_term * lss_term)


def compute_multi_fidelity_diagnostics(
    kappa_r_svd: float,
    kappa_r_pb: float,
    variance_svd: float,
    variance_pb: float,
    variance_d: float,
    iteration: int,
    total_budget: int,
    lss: float = 1.0,
    tau_lss: float = 1.0,
    lambda_lss: float = 1.0,
    tau_css: float = 1.0,
    weight_bounds: tuple[float, float] = (0.05, 0.8),
    current_energy: float | None = None,
    best_energy: float | None = None,
    initial_energy_gap: float | None = None,
) -> MultiFidelityDiagnostics:
    """Compute all diagnostic scores and weights.

    This is the main entry point for computing diagnostics during
    optimization. It computes all individual scores and derives the
    final weights.

    Args:
        kappa_r_svd: Residual fraction from SVD compression.
        kappa_r_pb: Residual fraction from Parity-Basis compression.
        variance_svd: Estimated variance of SVD energy estimate.
        variance_pb: Estimated variance of Parity-Basis estimate.
        variance_d: Estimated variance of Direct estimate.
        iteration: Current iteration number.
        total_budget: Total planned iterations.
        lss: Pre-computed Landscape Smoothness Score.
        tau_lss: LSS threshold for CSS formula.
        lambda_lss: LSS penalty strength for CSS formula.
        tau_css: Temperature for CSS-to-weights softmax.
        weight_bounds: (α_min, α_max) for weight clamping.
        current_energy: Current energy (for advanced EES).
        best_energy: Best energy seen (for advanced EES).
        initial_energy_gap: Initial energy range (for advanced EES).

    Returns:
        MultiFidelityDiagnostics with all scores and computed weights.

    Example:
        >>> diag = compute_multi_fidelity_diagnostics(
        ...     kappa_r_svd=0.1, kappa_r_pb=0.0,
        ...     variance_svd=0.5, variance_pb=0.8, variance_d=1.0,
        ...     iteration=50, total_budget=200
        ... )
        >>> print(f"Weights: {diag.weights}")
        >>> print(f"EES: {diag.ees:.3f}")
    """
    # Compression Quality Scores
    cqs_svd = compute_cqs(kappa_r_svd)
    cqs_pb = compute_cqs(kappa_r_pb)
    cqs_d = 1.0  # Direct has no compression

    # Variance Reduction Scores
    vrs_svd = compute_vrs(variance_d, variance_svd)
    vrs_pb = compute_vrs(variance_d, variance_pb)
    vrs_d = 1.0  # Direct is the baseline

    # Exploration-Exploitation Score
    ees = compute_ees(
        iteration=iteration,
        total_budget=total_budget,
        current_energy=current_energy,
        best_energy=best_energy,
        initial_energy_gap=initial_energy_gap,
    )

    # Composite Strategy Scores
    css_svd = compute_css(cqs_svd, vrs_svd, ees, lss, tau_lss, lambda_lss)
    css_pb = compute_css(cqs_pb, vrs_pb, ees, lss, tau_lss, lambda_lss)
    css_d = compute_css(cqs_d, vrs_d, ees, lss, tau_lss, lambda_lss)

    # Convert to weights
    weights = compute_weights_from_css(
        (css_svd, css_pb, css_d),
        tau=tau_css,
        bounds=weight_bounds,
    )

    return MultiFidelityDiagnostics(
        cqs_svd=cqs_svd,
        cqs_pb=cqs_pb,
        cqs_d=cqs_d,
        vrs_svd=vrs_svd,
        vrs_pb=vrs_pb,
        vrs_d=vrs_d,
        lss=lss,
        ees=ees,
        css_svd=css_svd,
        css_pb=css_pb,
        css_d=css_d,
        weights=weights,
        iteration=iteration,
    )
