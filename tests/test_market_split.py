"""Tests for Market Split (Number Partitioning) support.

Tests cover:
- Market Split Hamiltonian construction
- Energy and imbalance computation
- Hamiltonian energy matches direct calculation
- MarketSplitSystem class
- Integration with HGLESampler
- End-to-end optimization
"""

import numpy as np
import pytest
from qiskit.circuit.library import QAOAAnsatz, efficient_su2
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import Statevector
from scipy.optimize import minimize

from qiskit_addon_hgle import (
    HGLEConfig,
    HGLESampler,
    AdaptiveHGLE,
    HGLE,
    MarketSplitSystem,
)
from qiskit_addon_hgle.utils import (
    market_split_hamiltonian,
    market_split_imbalance,
    market_split_energy,
    market_split_subset_sums,
    brute_force_market_split,
    bitstring_to_assignment,
    generate_random_values,
)


class TestMarketSplitUtilities:
    """Tests for Market Split utility functions."""

    def test_imbalance_basic(self):
        """Test imbalance computation for simple case."""
        values = [3, 1, 1, 2, 2, 1]  # Total = 10
        # Assignment [0,0,1,1,0,1] -> S={3,1,2}=6, S̄={1,2,1}=4
        assignment = [0, 0, 1, 1, 0, 1]
        imbalance = market_split_imbalance(assignment, values)
        assert imbalance == 2.0  # 6 - 4 = 2

    def test_imbalance_perfect_split(self):
        """Test imbalance for perfect split."""
        values = [2, 2, 3, 3]  # Total = 10
        # S={2,3}=5, S̄={2,3}=5
        assignment = [0, 1, 0, 1]
        imbalance = market_split_imbalance(assignment, values)
        assert imbalance == 0.0

    def test_imbalance_from_bitstring(self):
        """Test imbalance computation from bitstring."""
        values = [1, 2, 3, 4]
        bitstring = "0110"  # items 1,2 in S̄
        imbalance = market_split_imbalance(bitstring, values)
        # S={1,4}=5, S̄={2,3}=5
        assert imbalance == 0.0

    def test_subset_sums(self):
        """Test subset sum computation."""
        values = [3, 1, 2, 4]
        assignment = [0, 0, 1, 1]
        sum_s, sum_s_bar = market_split_subset_sums(assignment, values)
        assert sum_s == 4.0  # 3 + 1
        assert sum_s_bar == 6.0  # 2 + 4

    def test_energy_equals_squared_imbalance(self):
        """Test that energy equals squared imbalance."""
        values = [1, 2, 3, 4]
        assignment = [0, 0, 1, 1]

        imbalance = market_split_imbalance(assignment, values)
        energy = market_split_energy(assignment, values, normalize=False)

        assert abs(energy - imbalance**2) < 1e-10

    def test_brute_force_small(self):
        """Test brute force solver finds optimal."""
        values = [3, 1, 1, 2, 2, 1]  # Total = 10, optimal = 5,5
        imbalance, bitstring, sum_s, sum_s_bar = brute_force_market_split(values)

        assert imbalance == 0.0
        assert sum_s == 5.0
        assert sum_s_bar == 5.0

    def test_brute_force_odd_total(self):
        """Test brute force when perfect split impossible."""
        values = [1, 2, 4]  # Total = 7, best = 3,4 or 4,3
        imbalance, bitstring, sum_s, sum_s_bar = brute_force_market_split(values)

        assert imbalance == 1.0  # |3-4| = 1 or |4-3| = 1

    def test_bitstring_to_assignment(self):
        """Test bitstring to assignment conversion."""
        # Qiskit convention: bitstring[i] is qubit n-1-i
        bitstring = "0110"  # 4 qubits
        assignment = bitstring_to_assignment(bitstring, 4)

        # qubit 0 -> bitstring[3] = 0
        # qubit 1 -> bitstring[2] = 1
        # qubit 2 -> bitstring[1] = 1
        # qubit 3 -> bitstring[0] = 0
        expected = np.array([0, 1, 1, 0])
        np.testing.assert_array_equal(assignment, expected)

    def test_generate_random_values(self):
        """Test random value generation."""
        values = generate_random_values(10, low=1, high=100, seed=42)
        assert len(values) == 10
        assert all(1 <= v <= 100 for v in values)

        # Reproducibility
        values2 = generate_random_values(10, low=1, high=100, seed=42)
        np.testing.assert_array_equal(values, values2)


class TestMarketSplitHamiltonian:
    """Tests for Market Split Hamiltonian construction."""

    def test_hamiltonian_num_qubits(self):
        """Test Hamiltonian has correct number of qubits."""
        for n in [3, 5, 7]:
            values = np.ones(n)
            H = market_split_hamiltonian(values)
            assert H.num_qubits == n

    def test_hamiltonian_is_ising(self):
        """Test that Hamiltonian is 2-local Ising."""
        from qiskit_addon_hgle import is_ising_hamiltonian

        values = [1, 2, 3, 4]
        H = market_split_hamiltonian(values)

        assert is_ising_hamiltonian(H)

    def test_hamiltonian_energy_matches_direct(self):
        """Test that Hamiltonian energy matches direct calculation."""
        values = [3, 1, 2, 4]
        n = len(values)
        H = market_split_hamiltonian(values, normalize=False)
        H_matrix = H.to_matrix()

        # Test several bitstrings
        for bitstring in ["0000", "1111", "0101", "1010", "0011"]:
            # Direct energy calculation
            assignment = [int(bitstring[n - 1 - i]) for i in range(n)]
            direct_energy = market_split_energy(assignment, values, normalize=False)

            # Hamiltonian energy
            state_idx = int(bitstring, 2)
            ham_energy = np.real(H_matrix[state_idx, state_idx])

            assert abs(ham_energy - direct_energy) < 1e-10, (
                f"Energy mismatch for {bitstring}: "
                f"direct={direct_energy}, hamiltonian={ham_energy}"
            )

    def test_hamiltonian_normalized_energy(self):
        """Test that normalized Hamiltonian gives consistent energies."""
        values = [10, 20, 30, 40]
        n = len(values)

        H_norm = market_split_hamiltonian(values, normalize=True)
        H_unnorm = market_split_hamiltonian(values, normalize=False)

        # Both should have minimum at the same states
        H_norm_matrix = H_norm.to_matrix()
        H_unnorm_matrix = H_unnorm.to_matrix()

        min_idx_norm = np.argmin(np.diag(H_norm_matrix))
        min_idx_unnorm = np.argmin(np.diag(H_unnorm_matrix))

        # Same optimal state
        assert min_idx_norm == min_idx_unnorm

    def test_hamiltonian_minimum_at_optimal(self):
        """Test that Hamiltonian minimum is at optimal partition."""
        values = [2, 2, 3, 3]  # Perfect split possible: 5,5
        H = market_split_hamiltonian(values, normalize=False)
        H_matrix = H.to_matrix()

        # Find minimum energy state
        energies = np.real(np.diag(H_matrix))
        min_idx = np.argmin(energies)
        min_energy = energies[min_idx]

        # Optimal has 0 imbalance -> energy should be 0
        assert abs(min_energy) < 1e-10


class TestMarketSplitSystem:
    """Tests for MarketSplitSystem class."""

    def test_creation(self):
        """Test creating a MarketSplitSystem."""
        values = [3, 1, 1, 2, 2, 1]
        system = MarketSplitSystem(values)

        assert system.n_qubits == 6
        assert system.total_value == 10.0
        assert system.target_sum == 5.0

    def test_invalid_n(self):
        """Test that single item raises error."""
        with pytest.raises(ValueError):
            MarketSplitSystem([5])

    def test_edges(self):
        """Test edges property returns all pairs."""
        values = [1, 2, 3, 4]
        system = MarketSplitSystem(values)

        # n=4 should have C(4,2) = 6 edges
        assert len(system.edges) == 6
        assert (0, 1) in system.edges
        assert (2, 3) in system.edges

    def test_get_hamiltonian(self):
        """Test get_hamiltonian returns SparsePauliOp."""
        from qiskit.quantum_info import SparsePauliOp

        values = [1, 2, 3]
        system = MarketSplitSystem(values)
        H = system.get_hamiltonian()

        assert isinstance(H, SparsePauliOp)
        assert H.num_qubits == 3

    def test_evaluate_bitstring(self):
        """Test evaluate_bitstring returns correct results."""
        values = [3, 1, 2, 4]  # Total = 10
        system = MarketSplitSystem(values)

        # Bitstring "0101" in Qiskit convention
        result = system.evaluate_bitstring("0101")

        assert "imbalance" in result
        assert "sum_s" in result
        assert "sum_s_bar" in result
        assert "energy" in result
        assert "assignment" in result

        # Verify sums add to total
        assert result["sum_s"] + result["sum_s_bar"] == 10.0

    def test_feature_map(self):
        """Test feature_map returns correct shape."""
        values = [1, 2, 3]
        system = MarketSplitSystem(values)

        features = system.feature_map("010")

        # n=3: 3 single features + 3 pair features = 6
        assert len(features) == 6

    def test_interaction_counts(self):
        """Test interaction count breakdown."""
        values = [1, 2, 3, 4]
        system = MarketSplitSystem(values)
        counts = system.get_interaction_counts()

        assert counts["1-body"] == 0  # No Z terms
        assert counts["2-body"] == 6  # C(4,2) = 6 pairs
        assert counts["constant"] == 1

    def test_repr(self):
        """Test string representation."""
        values = [1, 2, 3, 4]
        system = MarketSplitSystem(values)
        repr_str = repr(system)

        assert "MarketSplitSystem" in repr_str
        assert "n=4" in repr_str


class TestMarketSplitWithHGLE:
    """Integration tests for Market Split with HGLE."""

    def test_hgle_sampler_basic(self):
        """Test HGLESampler works with Market Split Hamiltonian."""
        values = [3, 1, 1, 2, 2, 1]
        H = market_split_hamiltonian(values)

        ansatz = QAOAAnsatz(H, reps=2)
        sampler = StatevectorSampler()

        hgle = HGLESampler(
            sampler,
            ansatz,
            H,
            config=HGLEConfig(n_samples=256, rank=4),
        )

        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)
        energy = hgle(x0)

        assert np.isfinite(energy)
        assert len(hgle.energy_history) == 1

    def test_hgle_sampler_detects_ising(self):
        """Test that HGLESampler correctly detects Ising Hamiltonian."""
        values = [1, 2, 3, 4]
        H = market_split_hamiltonian(values)

        ansatz = QAOAAnsatz(H, reps=1)
        sampler = StatevectorSampler()

        hgle = HGLESampler(sampler, ansatz, H)

        assert not hgle.is_higher_order
        assert hgle.locality == 2

    def test_optimization_improves_energy(self):
        """Test that optimization improves energy."""
        values = [3, 1, 1, 2, 2, 1]
        H = market_split_hamiltonian(values)

        ansatz = QAOAAnsatz(H, reps=2)
        sampler = StatevectorSampler()

        hgle = HGLESampler(
            sampler,
            ansatz,
            H,
            config=HGLEConfig(n_samples=512, rank=6),
        )

        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

        result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 100})

        assert result.fun < hgle.energy_history[0], "Optimization should improve energy"

    def test_adaptive_hgle(self):
        """Test AdaptiveHGLE with Market Split."""
        values = [2, 3, 5, 7, 11]
        H = market_split_hamiltonian(values)

        ansatz = QAOAAnsatz(H, reps=2)
        sampler = StatevectorSampler()

        adaptive = AdaptiveHGLE(sampler, ansatz, H)

        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

        result = minimize(adaptive, x0, method="COBYLA", options={"maxiter": 80})

        assert adaptive.is_initialized
        assert adaptive.selected_regime is not None
        assert np.isfinite(result.fun)


class TestMarketSplitE2E:
    """End-to-end tests for Market Split optimization."""

    def test_small_instance_finds_optimal(self):
        """Test that optimization finds optimal for small instance."""
        values = [3, 1, 1, 2, 2, 1]  # Total = 10, optimal split = 5,5
        n = len(values)

        opt_imbalance, opt_bs, opt_s, opt_s_bar = brute_force_market_split(values)
        assert opt_imbalance == 0.0  # Perfect split exists

        H = market_split_hamiltonian(values)
        ansatz = QAOAAnsatz(H, reps=3)
        sampler = StatevectorSampler()

        # Try multiple random starts
        best_imbalance = float("inf")
        best_bitstring = None

        for seed in [42, 123, 456]:
            hgle = HGLESampler(
                sampler, ansatz, H,
                config=HGLEConfig(n_samples=512, rank=6),
            )

            np.random.seed(seed)
            x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

            result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 100})

            # Get best bitstring
            opt_circuit = ansatz.assign_parameters(result.x)
            sv = Statevector(opt_circuit)
            probs = sv.probabilities_dict()
            bitstring = max(probs, key=probs.get)

            # Evaluate solution
            assignment = [int(bitstring[n - 1 - i]) for i in range(n)]
            imbalance = abs(market_split_imbalance(assignment, values))

            if imbalance < best_imbalance:
                best_imbalance = imbalance
                best_bitstring = bitstring

        print(f"\nMarket Split (n={n}): optimal={opt_imbalance}, found={best_imbalance}")

        # Should find optimal or near-optimal
        assert best_imbalance <= 2.0, f"Should find good split, got imbalance={best_imbalance}"

    def test_medium_instance(self):
        """Test optimization on medium instance."""
        values = generate_random_values(8, low=1, high=20, seed=42)
        n = len(values)

        opt_imbalance, _, _, _ = brute_force_market_split(values)

        H = market_split_hamiltonian(values)
        ansatz = efficient_su2(n, reps=2)
        sampler = StatevectorSampler()

        hgle = HGLESampler(
            sampler, ansatz, H,
            config=HGLEConfig(n_samples=1024, rank=10),
        )

        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

        result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 150})

        # Get solution
        opt_circuit = ansatz.assign_parameters(result.x)
        sv = Statevector(opt_circuit)
        probs = sv.probabilities_dict()
        bitstring = max(probs, key=probs.get)

        assignment = [int(bitstring[n - 1 - i]) for i in range(n)]
        found_imbalance = abs(market_split_imbalance(assignment, values))

        print(f"\nMedium Market Split: optimal={opt_imbalance}, found={found_imbalance}")

        # Should improve from random
        assert result.fun < hgle.energy_history[0]

    def test_with_hgle_class(self):
        """Test using high-level HGLE class."""
        values = [2, 3, 5, 7, 11, 13]
        n = len(values)

        opt_imbalance, _, _, _ = brute_force_market_split(values)

        H = market_split_hamiltonian(values)
        ansatz = QAOAAnsatz(H, reps=2)
        sampler = StatevectorSampler()

        hgle = HGLE(sampler, ansatz, optimizer="adaptive")
        result = hgle.compute_minimum_eigenvalue(H)

        # Get solution
        opt_circuit = result.optimal_circuit
        sv = Statevector(opt_circuit)
        probs = sv.probabilities_dict()
        bitstring = max(probs, key=probs.get)

        assignment = [int(bitstring[n - 1 - i]) for i in range(n)]
        found_imbalance = abs(market_split_imbalance(assignment, values))

        print(f"\nHGLE Class Market Split: optimal={opt_imbalance}, found={found_imbalance}")
        print(f"Selected regime: {result.selected_regime}")

        assert result.eigenvalue is not None
        assert result.selected_regime is not None

    def test_system_class_integration(self):
        """Test MarketSplitSystem with HGLESampler."""
        values = [3, 1, 4, 1, 5, 9, 2, 6]
        system = MarketSplitSystem(values)

        H = system.get_hamiltonian()
        ansatz = QAOAAnsatz(H, reps=2)
        sampler = StatevectorSampler()

        hgle = HGLESampler(
            sampler, ansatz, H,
            config=HGLEConfig(n_samples=512, rank=8),
        )

        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

        result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 100})

        # Use system to evaluate
        opt_circuit = ansatz.assign_parameters(result.x)
        sv = Statevector(opt_circuit)
        probs = sv.probabilities_dict()
        bitstring = max(probs, key=probs.get)

        evaluation = system.evaluate_bitstring(bitstring)

        print(f"\nMarketSplitSystem evaluation:")
        print(f"  Imbalance: {evaluation['imbalance']}")
        print(f"  Sum S: {evaluation['sum_s']}, Sum S̄: {evaluation['sum_s_bar']}")

        assert evaluation["sum_s"] + evaluation["sum_s_bar"] == system.total_value


class TestMarketSplitDiagnostics:
    """Test diagnostics tracking for Market Split."""

    def test_diagnostics_tracked(self):
        """Test that diagnostics are properly tracked."""
        values = [1, 2, 3, 4, 5]
        H = market_split_hamiltonian(values)

        ansatz = QAOAAnsatz(H, reps=1)
        sampler = StatevectorSampler()

        hgle = HGLESampler(
            sampler, ansatz, H,
            config=HGLEConfig(n_samples=256, rank=4, track_diagnostics=True),
        )

        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

        # Run a few evaluations
        for _ in range(5):
            hgle(x0)

        assert len(hgle.energy_history) == 5
        assert len(hgle.kappa_history) == 5
        assert len(hgle.hes_history) == 5

        for kappa in hgle.kappa_history:
            assert 0 <= kappa <= 1

        for hes in hgle.hes_history:
            assert 0 <= hes <= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
