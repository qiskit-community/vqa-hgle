# This code is a Qiskit project.
#
# (C) Copyright IBM 2024.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Base protocol for compression strategies."""

from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from ..compression import CompressionResult


@runtime_checkable
class CompressionStrategy(Protocol):
    """Protocol for pluggable compression strategies.

    Implement this protocol to create custom compression methods
    (e.g., VC-adaptive rank, gap-aware leverage, cached SVD).

    Example:
        >>> class MyStrategy:
        ...     def compress(self, A, energies, coefficients, *, rank=None, rank_fraction=0.5):
        ...         # Custom compression logic
        ...         return CompressionResult(...)
        >>>
        >>> hgle = HGLESampler(sampler, ansatz, cost_op, strategy=MyStrategy())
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
        """Compress feature matrix and estimate energy.

        Args:
            A: Feature matrix (n_samples × n_features).
            energies: Energy for each sample.
            coefficients: Hamiltonian coefficient vector.
            rank: Target rank (None = use rank_fraction).
            rank_fraction: Fraction of features if rank is None.

        Returns:
            CompressionResult with energy and diagnostics.
        """
        ...
