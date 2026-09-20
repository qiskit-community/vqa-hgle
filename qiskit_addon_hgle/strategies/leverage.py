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

"""Standard HGLE compression using leverage scores."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..compression import CompressionResult, compress_feature_matrix


@dataclass
class LeverageCompression:
    """Standard HGLE compression using leverage scores.

    This is the default compression strategy, implementing the
    core HGLE algorithm from the paper.

    Example:
        >>> strategy = LeverageCompression()
        >>> result = strategy.compress(A, energies, coefficients, rank=10)
    """

    def compress(
        self,
        A: NDArray[np.float64],
        energies: NDArray[np.float64],
        coefficients: NDArray[np.float64],
        *,
        rank: int | None = None,
        rank_fraction: float = 0.5,
    ) -> CompressionResult:
        """Compress using standard leverage-score weighting.

        Args:
            A: Feature matrix (n_samples × n_features).
            energies: Energy for each sample.
            coefficients: Hamiltonian coefficient vector.
            rank: Target rank (None = use rank_fraction).
            rank_fraction: Fraction of features if rank is None.

        Returns:
            CompressionResult with energy and diagnostics.
        """
        return compress_feature_matrix(
            A,
            energies,
            coefficients,
            rank=rank,
            rank_fraction=rank_fraction,
        )
