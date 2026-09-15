"""QFI (Quantum Fisher Information) trust-region algorithm.

Builds a per-axis exact sinusoid model of the objective and shapes the
trust-region constraint as an ellipsoid using the Quantum Fisher
Information matrix, rather than a Euclidean ball.

Reference:
    ``qfi_trust_region_vqa`` (sibling paper project): F. Chapters 4-7.
"""

from .axis_model import (
    AxisModel,
    HarmonicAxisModel,
    fit_axis_model,
    fit_axis_model_adaptive,
    fit_axis_model_harmonic,
)
from .gp_surrogate import GPSurrogate, warm_start_points
from .qfi_tr import AxisModelMismatchError, QFIParams, QFIResult, qfi_tr, solve_qfi_subproblem

__all__ = [
    "AxisModel",
    "HarmonicAxisModel",
    "fit_axis_model",
    "fit_axis_model_adaptive",
    "fit_axis_model_harmonic",
    "GPSurrogate",
    "warm_start_points",
    "AxisModelMismatchError",
    "QFIParams",
    "QFIResult",
    "qfi_tr",
    "solve_qfi_subproblem",
]
