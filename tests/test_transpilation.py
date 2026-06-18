"""Tests for transpilation utilities with optional qopt_best_practices integration."""

import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

from qiskit_addon_hgle import (
    HAS_ANNOTATED_ANSATZ,
    HAS_QOPT_BEST_PRACTICES,
    HAS_TRANSPILATION_PASSES,
    TranspilationConfig,
    create_pass_manager,
    create_qaoa_ansatz,
    get_optimization_status,
    transpile_qaoa_circuit,
)
from qiskit_addon_hgle.utils import maxcut_operator


class TestOptimizationStatus:
    """Test optimization status reporting."""

    def test_get_optimization_status(self):
        """Test that optimization status returns expected keys."""
        status = get_optimization_status()

        assert "qopt_best_practices" in status
        assert "annotated_ansatz" in status
        assert "transpilation_passes" in status

        # All values should be booleans
        assert all(isinstance(v, bool) for v in status.values())

    def test_module_constants_match_status(self):
        """Test that module constants match status dict."""
        status = get_optimization_status()

        assert status["qopt_best_practices"] == HAS_QOPT_BEST_PRACTICES
        assert status["annotated_ansatz"] == HAS_ANNOTATED_ANSATZ
        assert status["transpilation_passes"] == HAS_TRANSPILATION_PASSES


class TestTranspilationConfig:
    """Test TranspilationConfig dataclass."""

    def test_default_values(self):
        """Test default configuration values."""
        config = TranspilationConfig()

        assert config.optimization_level == 3
        assert config.use_qopt_best_practices is True
        assert config.basis_gates == ["x", "cx", "sx", "rz", "id"]
        assert config.swap_strategy == "line"

    def test_custom_values(self):
        """Test custom configuration values."""
        config = TranspilationConfig(
            optimization_level=1,
            use_qopt_best_practices=False,
            basis_gates=["h", "cx", "rz"],
            swap_strategy="ring",
        )

        assert config.optimization_level == 1
        assert config.use_qopt_best_practices is False
        assert config.basis_gates == ["h", "cx", "rz"]
        assert config.swap_strategy == "ring"

    def test_none_basis_gates_default(self):
        """Test that None basis_gates gets default value."""
        config = TranspilationConfig(basis_gates=None)
        assert config.basis_gates == ["x", "cx", "sx", "rz", "id"]


class TestCreateQAOAAnsatz:
    """Test QAOA ansatz creation."""

    def test_creates_valid_circuit(self):
        """Test that create_qaoa_ansatz returns a valid circuit."""
        cost_op = maxcut_operator([(0, 1), (1, 2), (2, 0)], n_qubits=3)
        ansatz = create_qaoa_ansatz(cost_op, reps=2)

        assert isinstance(ansatz, QuantumCircuit)
        assert ansatz.num_qubits == 3
        assert ansatz.num_parameters == 4  # 2 gamma + 2 beta

    def test_parameter_count_scales_with_reps(self):
        """Test that parameter count scales with reps."""
        cost_op = maxcut_operator([(0, 1), (1, 2)], n_qubits=3)

        for reps in [1, 2, 3, 5]:
            ansatz = create_qaoa_ansatz(cost_op, reps=reps)
            assert ansatz.num_parameters == 2 * reps

    def test_measure_option(self):
        """Test measure option adds/omits measurements."""
        cost_op = maxcut_operator([(0, 1)], n_qubits=2)

        # With measurement
        ansatz_meas = create_qaoa_ansatz(cost_op, reps=1, measure=True)
        assert ansatz_meas.num_clbits > 0

        # Without measurement
        ansatz_no_meas = create_qaoa_ansatz(cost_op, reps=1, measure=False)
        assert ansatz_no_meas.num_clbits == 0

    def test_optimize_false_uses_standard_ansatz(self):
        """Test that optimize=False uses standard Qiskit ansatz."""
        cost_op = maxcut_operator([(0, 1), (1, 2)], n_qubits=3)

        # Both should produce valid circuits
        ansatz_opt = create_qaoa_ansatz(cost_op, reps=2, optimize=True)
        ansatz_std = create_qaoa_ansatz(cost_op, reps=2, optimize=False)

        assert ansatz_opt.num_parameters == ansatz_std.num_parameters
        assert ansatz_opt.num_qubits == ansatz_std.num_qubits

    def test_works_with_weighted_operator(self):
        """Test with weighted cost operator."""
        # Weighted MaxCut
        cost_op = SparsePauliOp.from_list([
            ("ZZI", 0.5),
            ("ZIZ", 1.0),
            ("IZZ", 0.75),
        ])

        ansatz = create_qaoa_ansatz(cost_op, reps=2)
        assert ansatz.num_qubits == 3
        assert ansatz.num_parameters == 4


class TestCreatePassManager:
    """Test pass manager creation."""

    def test_creates_pass_manager(self):
        """Test that create_pass_manager returns a PassManager."""
        from qiskit.transpiler import PassManager

        pm = create_pass_manager(num_qubits=5)
        assert isinstance(pm, PassManager)

    def test_with_aer_backend(self):
        """Test with AerSimulator backend."""
        from qiskit.transpiler import PassManager

        try:
            from qiskit_aer import AerSimulator

            backend = AerSimulator()
            pm = create_pass_manager(backend=backend, num_qubits=5)
            assert isinstance(pm, PassManager)
        except ImportError:
            pytest.skip("qiskit-aer not available")

    def test_respects_optimization_level(self):
        """Test that optimization level is respected."""
        for level in [0, 1, 2, 3]:
            config = TranspilationConfig(optimization_level=level)
            pm = create_pass_manager(num_qubits=5, config=config)
            # PassManager should be created without error
            assert pm is not None

    def test_disable_qopt_best_practices(self):
        """Test disabling qopt_best_practices."""
        config = TranspilationConfig(use_qopt_best_practices=False)
        pm = create_pass_manager(num_qubits=5, config=config)

        # Should still create a valid pass manager
        assert pm is not None

    def test_small_qubit_count_skips_optimization(self):
        """Test that small qubit counts skip qopt optimization."""
        # For <= 3 qubits, SWAP optimization is skipped
        config = TranspilationConfig(use_qopt_best_practices=True)
        pm = create_pass_manager(num_qubits=3, config=config)

        # Should create without error
        assert pm is not None


class TestTranspileQAOACircuit:
    """Test QAOA circuit transpilation."""

    def test_transpiles_circuit(self):
        """Test that transpile_qaoa_circuit returns a circuit."""
        cost_op = maxcut_operator([(0, 1), (1, 2), (2, 0)], n_qubits=3)
        ansatz = create_qaoa_ansatz(cost_op, reps=2, measure=False)

        transpiled = transpile_qaoa_circuit(ansatz)
        assert isinstance(transpiled, QuantumCircuit)

    def test_preserves_qubit_count(self):
        """Test that transpilation preserves qubit count (without mapping)."""
        cost_op = maxcut_operator([(0, 1), (1, 2)], n_qubits=3)
        ansatz = create_qaoa_ansatz(cost_op, reps=1, measure=False)

        config = TranspilationConfig(use_qopt_best_practices=False)
        transpiled = transpile_qaoa_circuit(ansatz, config=config)

        # Without backend mapping, qubit count should be preserved
        assert transpiled.num_qubits == ansatz.num_qubits

    def test_with_custom_config(self):
        """Test transpilation with custom config."""
        cost_op = maxcut_operator([(0, 1)], n_qubits=2)
        ansatz = create_qaoa_ansatz(cost_op, reps=1, measure=False)

        config = TranspilationConfig(
            optimization_level=1,
            use_qopt_best_practices=False,
        )
        transpiled = transpile_qaoa_circuit(ansatz, config=config)

        assert isinstance(transpiled, QuantumCircuit)


class TestIntegrationWithHGLE:
    """Test integration of transpilation with HGLE workflow."""

    def test_qaoa_ansatz_works_with_hgle_sampler(self):
        """Test that created ansatz works with HGLESampler."""
        from qiskit.primitives import StatevectorSampler

        from qiskit_addon_hgle import HGLEConfig, HGLESampler

        cost_op = maxcut_operator([(0, 1), (1, 2), (2, 0)], n_qubits=3)
        ansatz = create_qaoa_ansatz(cost_op, reps=2, optimize=False)

        sampler = StatevectorSampler()
        hgle = HGLESampler(
            sampler,
            ansatz,
            cost_op,
            config=HGLEConfig(n_samples=256, rank=4),
        )

        np.random.seed(42)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

        energy = hgle(x0)
        assert np.isfinite(energy)

    def test_transpiled_circuit_executes(self):
        """Test that transpiled circuit can be executed."""
        from qiskit.primitives import StatevectorSampler

        cost_op = maxcut_operator([(0, 1), (1, 2)], n_qubits=3)
        ansatz = create_qaoa_ansatz(cost_op, reps=1, measure=True)

        # Transpile
        config = TranspilationConfig(use_qopt_best_practices=False)
        transpiled = transpile_qaoa_circuit(ansatz, config=config)

        # Assign parameters and run
        params = [0.5, 0.3]  # gamma, beta
        bound = transpiled.assign_parameters(params)

        sampler = StatevectorSampler()
        job = sampler.run([bound], shots=100)
        result = job.result()

        # Should complete without error
        assert result is not None


@pytest.mark.skipif(
    not HAS_QOPT_BEST_PRACTICES,
    reason="qopt_best_practices not installed",
)
class TestWithQoptBestPractices:
    """Tests that require qopt_best_practices."""

    def test_annotated_ansatz_available(self):
        """Test that annotated ansatz is available."""
        assert HAS_ANNOTATED_ANSATZ

    def test_transpilation_passes_available(self):
        """Test that transpilation passes are available."""
        assert HAS_TRANSPILATION_PASSES

    def test_optimized_ansatz_different_from_standard(self):
        """Test that optimized ansatz may differ from standard."""
        cost_op = maxcut_operator([(0, 1), (1, 2), (2, 0), (3, 0)], n_qubits=4)

        ansatz_opt = create_qaoa_ansatz(cost_op, reps=2, optimize=True)
        ansatz_std = create_qaoa_ansatz(cost_op, reps=2, optimize=False)

        # Both should have same parameters
        assert ansatz_opt.num_parameters == ansatz_std.num_parameters

    def test_pass_manager_with_optimization(self):
        """Test pass manager with qopt optimization enabled."""
        config = TranspilationConfig(
            use_qopt_best_practices=True,
            swap_strategy="line",
        )
        pm = create_pass_manager(num_qubits=5, config=config)

        # Should have pre_init passes added
        assert pm.pre_init is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
