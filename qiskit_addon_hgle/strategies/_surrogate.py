"""Surrogate strategy handler for GP-based probe screening.

This module implements the surrogate strategy that uses a Gaussian Process
model to predict energy values and screen out unpromising parameter points,
reducing the number of expensive quantum evaluations.

This is a private module - the underscore prefix indicates it is not part
of the public API.

Requires scikit-learn to be installed (optional dependency).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._base_handler import EvaluationContext, StrategyHandler
from ._registry import register_handler
from .configs import SurrogateConfig

# Check for scikit-learn availability
try:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False
    GaussianProcessRegressor = None


@dataclass
class SurrogatePrediction:
    """Prediction from the surrogate model.

    Attributes:
        mean: Predicted energy mean.
        std: Predicted standard deviation (uncertainty).
        acquisition: Acquisition function value (UCB).
    """

    mean: float
    std: float
    acquisition: float


@register_handler(SurrogateConfig)
class _SurrogateHandler(StrategyHandler[SurrogateConfig]):
    """Handler for GP-based surrogate screening strategy.

    This handler maintains a Gaussian Process surrogate model that learns
    the energy landscape from past evaluations. It uses the model to predict
    whether a new parameter point is worth evaluating on the quantum computer.

    The acquisition function is Upper Confidence Bound (UCB):
        UCB(θ) = -μ(θ) + κ * σ(θ)

    where μ is the predicted mean, σ is the predicted std, and κ controls
    exploration vs exploitation. Lower energy is better, so we use -μ.

    Points with high UCB (low predicted energy or high uncertainty) are
    evaluated; points with low UCB are skipped and the surrogate prediction
    is used instead.
    """

    def __init__(self, config: SurrogateConfig) -> None:
        """Initialize surrogate handler.

        Args:
            config: SurrogateConfig with GP parameters.
        """
        super().__init__(config)
        self._X_train: list[NDArray[np.float64]] = []
        self._y_train: list[float] = []
        self._gp: GaussianProcessRegressor | None = None
        self._best_energy: float = float("inf")
        self._best_idx: int = -1  # Track index of best observation
        self._is_fitted: bool = False
        self._last_prediction: SurrogatePrediction | None = None
        self._last_prediction_params: NDArray[np.float64] | None = None

        if not _HAS_SKLEARN:
            warnings.warn(
                "scikit-learn is not installed. Surrogate strategy will be disabled. "
                "Install with: pip install scikit-learn",
                UserWarning,
                stacklevel=2,
            )
            return

        # Build kernel with learnable or fixed bounds
        if config.learn_hyperparameters:
            # Allow optimization within reasonable bounds (10x range)
            lengthscale_bounds = (
                config.kernel_lengthscale / 10,
                config.kernel_lengthscale * 10,
            )
            variance_bounds = (
                config.kernel_variance / 10,
                config.kernel_variance * 10,
            )
            noise_bounds = (
                config.noise_variance / 10,
                max(config.noise_variance * 10, 1.0),
            )

            kernel = (
                ConstantKernel(config.kernel_variance, constant_value_bounds=variance_bounds)
                * RBF(
                    length_scale=config.kernel_lengthscale,
                    length_scale_bounds=lengthscale_bounds,
                )
                + WhiteKernel(
                    noise_level=config.noise_variance,
                    noise_level_bounds=noise_bounds,
                )
            )
            n_restarts = config.n_restarts_optimizer
        else:
            # Fixed hyperparameters (original behavior for backward compatibility)
            kernel = (
                ConstantKernel(config.kernel_variance, constant_value_bounds="fixed")
                * RBF(
                    length_scale=config.kernel_lengthscale,
                    length_scale_bounds="fixed",
                )
                + WhiteKernel(
                    noise_level=config.noise_variance,
                    noise_level_bounds="fixed",
                )
            )
            n_restarts = 0

        self._gp = GaussianProcessRegressor(
            kernel=kernel,
            alpha=0.0,  # Noise is in the kernel
            normalize_y=True,
            n_restarts_optimizer=n_restarts,
        )

    def should_skip_evaluation(self, ctx: EvaluationContext) -> bool:
        """Decide whether to skip quantum evaluation.

        Uses the surrogate to predict if the point is promising enough
        to warrant an expensive quantum evaluation.

        Args:
            ctx: Evaluation context with current parameters.

        Returns:
            True to skip evaluation, False to proceed.
        """
        return not self.should_evaluate(ctx.transformed_params)

    def get_skip_result(self, ctx: EvaluationContext) -> float | None:
        """Return predicted energy when skipping evaluation.

        If return_predictions is False (the safer default), returns None
        which causes the sampler to still perform the actual evaluation.

        Args:
            ctx: Evaluation context.

        Returns:
            Predicted energy from surrogate model, or None if return_predictions
            is False (causing the sampler to perform actual evaluation).
        """
        if not self.config.return_predictions:
            return None
        return self.get_predicted_energy(ctx.transformed_params)

    def on_evaluation_complete(
        self, ctx: EvaluationContext, energy: float
    ) -> None:
        """Add observation to surrogate training set.

        Args:
            ctx: Final evaluation context.
            energy: Compressed energy estimate.
        """
        self.add_observation(ctx.transformed_params, energy)

    def pop_matching_prediction(
        self,
        params: NDArray[np.float64],
    ) -> SurrogatePrediction | None:
        """Retrieve and clear the last prediction if it was made for these params.

        The prediction cached by `should_evaluate` is only meaningful for the
        exact point it was computed for; once consumed (matched or not) it is
        discarded so a stale prediction can never be paired with an unrelated
        real evaluation.

        Args:
            params: Parameters of the real evaluation about to be recorded.

        Returns:
            The cached SurrogatePrediction if it matches params, else None.
        """
        prediction = self._last_prediction
        prediction_params = self._last_prediction_params
        self._last_prediction = None
        self._last_prediction_params = None

        if prediction is None or prediction_params is None:
            return None
        if not np.allclose(prediction_params, params):
            return None
        return prediction

    @property
    def is_available(self) -> bool:
        """Whether the surrogate is available (sklearn installed)."""
        return _HAS_SKLEARN and self._gp is not None

    @property
    def n_observations(self) -> int:
        """Number of observations in training set."""
        return len(self._X_train)

    @property
    def is_ready(self) -> bool:
        """Whether the surrogate has enough data to make predictions."""
        return self.is_available and self.n_observations >= self.config.n_initial

    def add_observation(
        self,
        params: NDArray[np.float64],
        energy: float,
    ) -> None:
        """Add an observation to the training set.

        Args:
            params: Parameter values.
            energy: Observed energy value.
        """
        if not self.is_available:
            return

        self._X_train.append(params.copy())
        self._y_train.append(energy)

        # Track best energy seen and its index
        if energy < self._best_energy:
            self._best_energy = energy
            self._best_idx = len(self._X_train) - 1

        # Enforce maximum training set size with smart eviction
        # Never evict the best observation
        while len(self._X_train) > self.config.max_training_points:
            # Find oldest non-best observation to evict
            evict_idx = 0
            if evict_idx == self._best_idx:
                evict_idx = 1  # Evict second-oldest if oldest is best

            self._X_train.pop(evict_idx)
            self._y_train.pop(evict_idx)

            # Update best_idx if it shifted
            if self._best_idx > evict_idx:
                self._best_idx -= 1

        # Mark as needing refit
        self._is_fitted = False

    def _fit_if_needed(self) -> None:
        """Fit the GP model if there are new observations."""
        if self._is_fitted or not self.is_available:
            return

        if len(self._X_train) < 2:
            return

        X = np.array(self._X_train)
        y = np.array(self._y_train)

        try:
            self._gp.fit(X, y)
            self._is_fitted = True
        except Exception:
            # GP fitting can fail in edge cases; fall back to no predictions
            self._is_fitted = False

    def predict(
        self,
        params: NDArray[np.float64],
    ) -> SurrogatePrediction | None:
        """Predict energy at a parameter point.

        Args:
            params: Parameter values to predict.

        Returns:
            SurrogatePrediction with mean, std, and acquisition value,
            or None if prediction is not available.
        """
        if not self.is_ready:
            return None

        self._fit_if_needed()

        if not self._is_fitted:
            return None

        try:
            X_pred = params.reshape(1, -1)
            mean, std = self._gp.predict(X_pred, return_std=True)
            mean_val = float(mean[0])
            std_val = float(std[0])

            # UCB acquisition: lower energy is better, so use -mean
            # High acquisition = worth evaluating (low mean OR high uncertainty)
            acquisition = -mean_val + self.config.ucb_kappa * std_val

            return SurrogatePrediction(
                mean=mean_val,
                std=std_val,
                acquisition=acquisition,
            )
        except Exception:
            return None

    def should_evaluate(
        self,
        params: NDArray[np.float64],
    ) -> bool:
        """Decide whether to evaluate this point on the quantum computer.

        Uses the surrogate to predict if the point is promising enough
        to warrant an expensive quantum evaluation.

        The skip logic uses confidence intervals: we only skip a point if
        we're confident (at skip_confidence level) that it's worse than
        the best observed energy. This means the lower confidence bound
        of the prediction must be above the best energy.

        Args:
            params: Parameter values to potentially evaluate.

        Returns:
            True if the point should be evaluated, False to skip.
        """
        # Always evaluate during initial data collection phase
        if self.n_observations < self.config.n_initial:
            return True

        if not self.is_available:
            return True

        prediction = self.predict(params)
        if prediction is None:
            return True

        self._last_prediction = prediction
        self._last_prediction_params = params.copy()

        # Evaluate if predicted improvement over best is significant
        predicted_improvement = self._best_energy - prediction.mean
        if predicted_improvement > self.config.improvement_threshold:
            return True

        # Compute z-score for the configured confidence level
        # For skip_confidence=0.95, z_score ~ 1.96; for 0.99, z_score ~ 2.58
        from scipy import stats
        z_score = stats.norm.ppf((1 + self.config.skip_confidence) / 2)

        # Skip only if we're confident the point is worse than best.
        # The lower confidence bound represents the optimistic estimate.
        # For minimization, skip if even the optimistic estimate is worse (higher).
        lower_bound = prediction.mean - z_score * prediction.std

        if lower_bound > self._best_energy:
            # Confident this point is worse than best - can skip
            return False

        # Otherwise, uncertainty is too high or point might be good - evaluate
        return True

    def get_predicted_energy(
        self,
        params: NDArray[np.float64],
    ) -> float | None:
        """Get the surrogate's predicted energy for a point.

        Used when skipping quantum evaluation to return a predicted value.

        Args:
            params: Parameter values.

        Returns:
            Predicted energy, or None if prediction unavailable.
        """
        prediction = self.predict(params)
        if prediction is None:
            return None
        return prediction.mean

    def clear(self) -> None:
        """Clear all training data and reset the model."""
        self._X_train = []
        self._y_train = []
        self._best_energy = float("inf")
        self._best_idx = -1
        self._is_fitted = False
        self._last_prediction = None
        self._last_prediction_params = None

    @property
    def best_energy(self) -> float:
        """Best energy observed so far."""
        return self._best_energy

    @property
    def training_data(self) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
        """Get the training data as arrays.

        Returns:
            Tuple of (X, y) arrays, or None if no data.
        """
        if not self._X_train:
            return None
        return np.array(self._X_train), np.array(self._y_train)
