# This code is a Qiskit project.
#
# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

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
