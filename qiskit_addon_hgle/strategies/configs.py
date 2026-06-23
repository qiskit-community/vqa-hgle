"""Configuration dataclasses for composable strategies.

These config classes enable strategy composition via optional fields in HGLEConfig.
Each config controls a specific strategy layer in the HGLE pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class WarmstartConfig:
    """Configuration for sample reuse via importance sampling.

    Enables reusing samples from previous iterations with importance weights,
    reducing the number of fresh circuit evaluations needed.

    Attributes:
        reuse_fraction: Fraction of samples to reuse from cache (0.0 to 1.0).
        min_effective_samples: Minimum effective sample size threshold for reuse.
        max_weight_ratio: Maximum importance weight ratio (for clipping).
    """

    reuse_fraction: float = 0.5
    min_effective_samples: int = 50
    max_weight_ratio: float = 10.0


@dataclass
class LayerCollapseConfig:
    """Configuration for fixing early QAOA layers to universal values.

    Fixes the first n layers to known-optimal universal parameter values,
    reducing the effective optimization dimension from 2p to 2(p - n_layers_to_fix).

    Attributes:
        n_layers_to_fix: Number of early layers to fix (default 1).
        use_universal_params: Whether to use known optimal values for MaxCut.
        gamma_universal: Universal gamma value for p=1 MaxCut on 3-regular graphs.
        beta_universal: Universal beta value for p=1 MaxCut on 3-regular graphs.
    """

    n_layers_to_fix: int = 1
    use_universal_params: bool = True
    gamma_universal: float = 0.6155
    beta_universal: float = 0.3927


@dataclass
class SurrogateConfig:
    """Configuration for Gaussian Process surrogate pre-screening.

    Uses a GP surrogate model to pre-screen probe directions, skipping
    expensive quantum evaluations for unpromising parameter points.

    The surrogate predicts energy at candidate points and uses an acquisition
    function (Upper Confidence Bound) to decide which points are worth
    evaluating on the quantum computer.

    Requires scikit-learn to be installed (optional dependency).

    Attributes:
        n_initial: Number of initial evaluations before screening starts.
        kernel_lengthscale: Initial RBF kernel lengthscale. For parameters
            in [-pi, pi], a value around pi (3.14) is recommended.
        kernel_variance: Initial signal variance for RBF kernel.
        noise_variance: Observation noise variance.
        ucb_kappa: Upper confidence bound exploration coefficient.
        max_training_points: Maximum number of points in GP training set.
        improvement_threshold: Minimum predicted improvement to evaluate.
        learn_hyperparameters: Whether to optimize kernel hyperparameters.
            When True, the GP learns optimal lengthscale and variance.
        n_restarts_optimizer: Number of restarts for hyperparameter optimization.
            Only used when learn_hyperparameters is True.
        skip_confidence: Confidence level for skipping evaluations (0 to 1).
            Higher values require more certainty before skipping.
        return_predictions: Whether to return GP predictions for skipped points.
            If False (default), evaluations flagged for skipping are still
            performed, making the surrogate advisory rather than authoritative.
            Set to True for aggressive screening that returns predictions.
    """

    n_initial: int = 10
    kernel_lengthscale: float = 3.14  # Appropriate for parameters in [-pi, pi]
    kernel_variance: float = 1.0
    noise_variance: float = 0.1
    ucb_kappa: float = 2.0
    max_training_points: int = 100
    improvement_threshold: float = 0.01
    learn_hyperparameters: bool = True
    n_restarts_optimizer: int = 5
    skip_confidence: float = 0.95
    return_predictions: bool = False


@dataclass
class AdaptiveShotsConfig:
    """Configuration for variance-aware shot allocation.

    Allocates measurement shots non-uniformly based on probe importance,
    concentrating precision where it matters most.

    Attributes:
        min_shots_per_probe: Minimum shots allocated to any probe.
        importance_exponent: Exponent for importance weight calculation.
        distance_decay: Gaussian decay rate for distance-based importance.
    """

    min_shots_per_probe: int = 32
    importance_exponent: float = 1.0
    distance_decay: float = 2.0
