"""HGLESampler: Stateful HGLE compression wrapper for Qiskit Sampler primitives."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from qiskit.circuit import QuantumCircuit
from qiskit.primitives import BaseSamplerV2
from qiskit.quantum_info import SparsePauliOp

from .compression import CompressionResult
from .diagnostics import HESDiagnostics, compute_hes
from .features import build_ising_features, extract_ising_structure
from .features_higher_order import (
    build_higher_order_features,
    extract_higher_order_structure,
    get_hamiltonian_locality,
)
from .strategies.base import CompressionStrategy
from .strategies.leverage import LeverageCompression


def _extract_counts(pub_result) -> dict[str, int]:
    """Extract counts from a sampler PubResult, handling different backends.

    This abstracts away differences in how backends return measurement results.

    Args:
        pub_result: A PubResult from sampler.run().result()[i]

    Returns:
        Dictionary mapping bitstrings to counts.

    Raises:
        ValueError: If counts cannot be extracted from the result.
    """
    data = pub_result.data

    for attr in ["meas", "c", "cr"]:
        if hasattr(data, attr):
            bit_array = getattr(data, attr)
            if hasattr(bit_array, "get_counts"):
                return bit_array.get_counts()

    for attr in dir(data):
        if not attr.startswith("_"):
            obj = getattr(data, attr)
            if hasattr(obj, "get_counts"):
                return obj.get_counts()

    raise ValueError(
        f"Could not extract counts from sampler result. "
        f"Available data attributes: {[a for a in dir(data) if not a.startswith('_')]}"
    )


@dataclass
class HGLEConfig:
    """Configuration for HGLESampler.

    Attributes:
        rank: Target compression rank (None = auto based on rank_fraction).
        rank_fraction: Fraction of features to keep if rank is None.
        n_samples: Shots per evaluation.
        tau: Boltzmann temperature for weighting.
        track_diagnostics: Whether to compute HES diagnostics.
    """

    rank: int | None = None
    rank_fraction: float = 0.5
    n_samples: int = 1024
    tau: float = 1.0
    track_diagnostics: bool = True


@dataclass
class HGLEEvaluation:
    """Result from a single HGLE evaluation.

    Attributes:
        energy: Compressed energy estimate.
        compression: Full compression details.
        diagnostics: HES diagnostics (if enabled).
        counts: Raw measurement counts.
    """

    energy: float
    compression: CompressionResult
    diagnostics: HESDiagnostics | None
    counts: dict[str, int]


class HGLESampler:
    """HGLE compression wrapper for Qiskit Sampler primitives.

    This class wraps a BaseSamplerV2 and provides compressed energy estimates
    using Hamiltonian-Guided Leverage Embedding. It can be used as a callable
    with any optimizer.

    Layer 2 in the architecture: provides stateful compression on top of
    the pure functions in Layer 1.

    Supports both standard Ising Hamiltonians (Z, ZZ terms) and higher-order
    Hamiltonians (up to 4-body ZZZZ terms like LABS). The appropriate feature
    builder is auto-selected based on Hamiltonian locality.

    Args:
        sampler: Qiskit Sampler primitive.
        ansatz: Parameterized quantum circuit (e.g., QAOAAnsatz).
        cost_operator: The cost Hamiltonian as SparsePauliOp.
        config: HGLE configuration.
        strategy: Compression strategy (default: LeverageCompression).

    Example:
        >>> from qiskit.circuit.library import QAOAAnsatz
        >>> from qiskit.primitives import StatevectorSampler
        >>>
        >>> ansatz = QAOAAnsatz(cost_op, reps=2)
        >>> hgle = HGLESampler(StatevectorSampler(), ansatz, cost_op)
        >>>
        >>> # Use as objective function with any optimizer
        >>> from scipy.optimize import minimize
        >>> result = minimize(hgle, x0, method="COBYLA")
        >>>
        >>> # Also works with higher-order Hamiltonians (e.g., LABS)
        >>> from qiskit_addon_hgle.utils import labs_hamiltonian
        >>> H_labs = labs_hamiltonian(n=7)
        >>> hgle_labs = HGLESampler(sampler, ansatz, H_labs)
    """

    def __init__(
        self,
        sampler: BaseSamplerV2,
        ansatz: QuantumCircuit,
        cost_operator: SparsePauliOp,
        config: HGLEConfig | None = None,
        strategy: CompressionStrategy | None = None,
    ):
        self._sampler = sampler
        self._ansatz = ansatz
        self._cost_operator = cost_operator
        self._config = config or HGLEConfig()
        self._strategy = strategy or LeverageCompression()

        # Auto-detect Hamiltonian locality and use appropriate extraction
        self._locality = get_hamiltonian_locality(cost_operator)

        if self._locality <= 2:
            # Standard Ising Hamiltonian - use existing optimized path
            self._edges, self._coefficients = extract_ising_structure(cost_operator)
            self._interactions = None  # Not needed for Ising
            self._is_higher_order = False
        else:
            # Higher-order Hamiltonian (e.g., LABS with 4-body terms)
            self._interactions, self._coefficients, _ = extract_higher_order_structure(
                cost_operator, max_locality=4
            )
            # Build edges list for compatibility (2-body interactions only)
            self._edges = [
                (inter[0], inter[1])
                for inter in self._interactions
                if len(inter) == 2
            ]
            self._is_higher_order = True

        self._circuit = ansatz.copy()
        if not self._circuit.cregs:
            self._circuit.measure_all()

        self._eval_count = 0
        self._history: list[HGLEEvaluation] = []

    def __call__(self, params: NDArray[np.float64]) -> float:
        """Evaluate compressed energy (callable interface for optimizers).

        Args:
            params: QAOA parameters [γ₁, ..., γₚ, β₁, ..., βₚ].

        Returns:
            Compressed energy estimate.
        """
        result = self.evaluate(params)
        return result.energy

    def evaluate(self, params: NDArray[np.float64]) -> HGLEEvaluation:
        """Full evaluation with diagnostics.

        Args:
            params: QAOA parameters.

        Returns:
            HGLEEvaluation with energy, compression details, and diagnostics.
        """
        self._eval_count += 1

        job = self._sampler.run(
            [(self._circuit, params)],
            shots=self._config.n_samples,
        )
        result = job.result()[0]
        counts = _extract_counts(result)

        # Use appropriate feature builder based on Hamiltonian locality
        if self._is_higher_order:
            A, energies = build_higher_order_features(
                counts, self._interactions, self._coefficients
            )
        else:
            A, energies = build_ising_features(
                counts, self._edges, self._coefficients
            )

        counts_array = np.array(list(counts.values()))

        compression = self._strategy.compress(
            A,
            energies,
            self._coefficients,
            rank=self._config.rank,
            rank_fraction=self._config.rank_fraction,
        )

        diagnostics = None
        if self._config.track_diagnostics:
            diagnostics = compute_hes(
                A,
                energies,
                counts_array,
                self._coefficients,
                tau=self._config.tau,
                rank=compression.rank,
            )

        evaluation = HGLEEvaluation(
            energy=compression.energy,
            compression=compression,
            diagnostics=diagnostics,
            counts=counts,
        )

        self._history.append(evaluation)
        return evaluation

    @property
    def eval_count(self) -> int:
        """Number of evaluations performed."""
        return self._eval_count

    @property
    def history(self) -> list[HGLEEvaluation]:
        """History of all evaluations."""
        return self._history

    @property
    def kappa_history(self) -> list[float]:
        """Residual fraction κ_r from each evaluation."""
        return [e.compression.kappa_r for e in self._history]

    @property
    def hes_history(self) -> list[float]:
        """HES score from each evaluation (if diagnostics enabled)."""
        return [e.diagnostics.hes for e in self._history if e.diagnostics is not None]

    @property
    def energy_history(self) -> list[float]:
        """Energy estimate from each evaluation."""
        return [e.energy for e in self._history]

    def reset(self) -> None:
        """Reset evaluation counter and history."""
        self._eval_count = 0
        self._history = []

    def get_latest_diagnostics(self) -> HESDiagnostics | None:
        """Get diagnostics from the most recent evaluation."""
        if self._history and self._history[-1].diagnostics:
            return self._history[-1].diagnostics
        return None

    @property
    def config(self) -> HGLEConfig:
        """Current configuration."""
        return self._config

    @property
    def strategy(self) -> CompressionStrategy:
        """Current compression strategy."""
        return self._strategy

    @property
    def edges(self) -> list[tuple[int, int]]:
        """Ising graph edges (2-body interactions only)."""
        return self._edges

    @property
    def coefficients(self) -> NDArray[np.float64]:
        """Hamiltonian coefficient vector."""
        return self._coefficients

    @property
    def interactions(self) -> list[tuple[int, ...]] | None:
        """All interaction tuples (for higher-order Hamiltonians).

        Returns None for standard Ising Hamiltonians (use `edges` instead).
        """
        return self._interactions

    @property
    def locality(self) -> int:
        """Maximum locality of the Hamiltonian (2 for Ising, up to 4 for LABS)."""
        return self._locality

    @property
    def is_higher_order(self) -> bool:
        """Whether the Hamiltonian has higher-order (>2-body) terms."""
        return self._is_higher_order
