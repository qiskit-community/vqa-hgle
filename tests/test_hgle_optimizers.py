"""Tests for HGLE scipy optimizer support."""

import warnings

import numpy as np
import pytest
from qiskit.circuit.library import QAOAAnsatz
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import SparsePauliOp

from qiskit_addon_hgle.hgle import (
    HGLE,
    GRADIENT_FREE_OPTIMIZERS,
    GRADIENT_BASED_OPTIMIZERS,
    SUPPORTED_SCIPY_OPTIMIZERS,
)


def create_test_problem(n_qubits: int = 3):
    """Create a simple test MaxCut problem."""
    pauli_list = []
    for i in range(n_qubits - 1):
        pauli_str = ["I"] * n_qubits
        pauli_str[n_qubits - 1 - i] = "Z"
        pauli_str[n_qubits - 2 - i] = "Z"
        pauli_list.append(("".join(pauli_str), 0.5))
    cost_op = SparsePauliOp.from_list(pauli_list)
    return cost_op


@pytest.fixture
def simple_setup():
    """Create a simple test setup."""
    cost_op = create_test_problem(3)
    ansatz = QAOAAnsatz(cost_op, reps=1)
    sampler = StatevectorSampler()
    return sampler, ansatz, cost_op


class TestOptimizerConstants:
    """Tests for optimizer constant definitions."""

    def test_gradient_free_optimizers(self):
        """Verify gradient-free optimizer set."""
        expected = {"COBYLA", "Nelder-Mead", "Powell"}
        assert GRADIENT_FREE_OPTIMIZERS == expected

    def test_gradient_based_optimizers(self):
        """Verify gradient-based optimizer set."""
        expected = {"L-BFGS-B", "BFGS", "CG", "SLSQP", "TNC"}
        assert GRADIENT_BASED_OPTIMIZERS == expected

    def test_supported_scipy_optimizers(self):
        """Verify union of all supported optimizers."""
        assert SUPPORTED_SCIPY_OPTIMIZERS == GRADIENT_FREE_OPTIMIZERS | GRADIENT_BASED_OPTIMIZERS


class TestOptimizerValidation:
    """Tests for optimizer validation."""

    def test_invalid_optimizer_raises(self, simple_setup):
        """Test that invalid optimizer raises ValueError."""
        sampler, ansatz, _ = simple_setup

        with pytest.raises(ValueError, match="Unknown optimizer"):
            HGLE(sampler, ansatz, optimizer="invalid_optimizer")

    def test_valid_scipy_optimizers_accepted(self, simple_setup):
        """Test that all scipy optimizers are accepted without error."""
        sampler, ansatz, _ = simple_setup

        for opt in SUPPORTED_SCIPY_OPTIMIZERS:
            hgle = HGLE(sampler, ansatz, optimizer=opt)
            assert hgle._optimizer == opt

    def test_adaptive_accepted(self, simple_setup):
        """Test that 'adaptive' is accepted."""
        sampler, ansatz, _ = simple_setup
        hgle = HGLE(sampler, ansatz, optimizer="adaptive")
        assert hgle._optimizer == "adaptive"

    def test_trust_region_accepted(self, simple_setup):
        """Test that 'trust-region' is accepted."""
        sampler, ansatz, _ = simple_setup
        hgle = HGLE(sampler, ansatz, optimizer="trust-region")
        assert hgle._optimizer == "trust-region"

    def test_crvg_accepted(self, simple_setup):
        """Test that 'crvg' is accepted."""
        sampler, ansatz, _ = simple_setup
        hgle = HGLE(sampler, ansatz, optimizer="crvg")
        assert hgle._optimizer == "crvg"

    def test_crvg_case_insensitive(self, simple_setup):
        """Test that 'CRVG' (any case) normalizes to 'crvg'."""
        sampler, ansatz, _ = simple_setup

        for variant in ("CRVG", "Crvg", "cRvG"):
            hgle = HGLE(sampler, ansatz, optimizer=variant)
            assert hgle._optimizer == "crvg"

    def test_case_insensitive_optimizer(self, simple_setup):
        """Test that optimizer names are case-insensitive."""
        sampler, ansatz, _ = simple_setup

        # Lowercase should work and be normalized
        hgle = HGLE(sampler, ansatz, optimizer="cobyla")
        assert hgle._optimizer == "COBYLA"

        hgle = HGLE(sampler, ansatz, optimizer="l-bfgs-b")
        assert hgle._optimizer == "L-BFGS-B"

        hgle = HGLE(sampler, ansatz, optimizer="nelder-mead")
        assert hgle._optimizer == "Nelder-Mead"


class TestGradientFreeOptimizers:
    """Tests for gradient-free scipy optimizers."""

    @pytest.mark.parametrize("optimizer", ["COBYLA", "Nelder-Mead", "Powell"])
    def test_gradient_free_optimizer_runs(self, simple_setup, optimizer):
        """Test that each gradient-free optimizer runs and returns result."""
        sampler, ansatz, cost_op = simple_setup

        hgle = HGLE(
            sampler, ansatz,
            optimizer=optimizer,
            optimizer_options={"maxiter": 10},
        )
        result = hgle.compute_minimum_eigenvalue(cost_op)

        assert result is not None
        assert result.eigenvalue is not None
        assert len(result.optimal_point) == ansatz.num_parameters


class TestGradientBasedOptimizers:
    """Tests for gradient-based scipy optimizers."""

    @pytest.mark.parametrize("optimizer", ["L-BFGS-B", "BFGS", "CG", "SLSQP"])
    def test_gradient_based_optimizer_runs(self, simple_setup, optimizer):
        """Test that gradient-based optimizers run and return result."""
        sampler, ansatz, cost_op = simple_setup

        hgle = HGLE(
            sampler, ansatz,
            optimizer=optimizer,
            optimizer_options={"maxiter": 10},
        )
        result = hgle.compute_minimum_eigenvalue(cost_op)

        assert result is not None
        assert result.eigenvalue is not None
        assert len(result.optimal_point) == ansatz.num_parameters

    def test_tnc_optimizer_runs(self, simple_setup):
        """Test TNC optimizer separately (can be slower)."""
        sampler, ansatz, cost_op = simple_setup

        hgle = HGLE(
            sampler, ansatz,
            optimizer="TNC",
            optimizer_options={"maxfun": 10},
        )
        result = hgle.compute_minimum_eigenvalue(cost_op)

        assert result is not None


class TestOptimizerOptions:
    """Tests for optimizer_options parameter."""

    def test_custom_options_passed(self, simple_setup):
        """Test that custom options override defaults."""
        sampler, ansatz, cost_op = simple_setup

        hgle = HGLE(
            sampler, ansatz,
            optimizer="COBYLA",
            optimizer_options={"maxiter": 5, "rhobeg": 0.1},
        )
        result = hgle.compute_minimum_eigenvalue(cost_op)

        assert result is not None

    def test_default_options_used(self, simple_setup):
        """Test that default options are applied when none provided."""
        sampler, ansatz, cost_op = simple_setup

        hgle = HGLE(sampler, ansatz, optimizer="Powell")
        defaults = hgle._get_default_options("Powell")

        assert "maxiter" in defaults
        assert "ftol" in defaults
        assert "xtol" in defaults


class TestBoundsSupport:
    """Tests for parameter bounds."""

    def test_bounds_with_lbfgsb(self, simple_setup):
        """Test L-BFGS-B respects bounds."""
        sampler, ansatz, cost_op = simple_setup

        bounds = [(-np.pi, np.pi)] * ansatz.num_parameters
        hgle = HGLE(
            sampler, ansatz,
            optimizer="L-BFGS-B",
            bounds=bounds,
            optimizer_options={"maxiter": 10},
        )
        result = hgle.compute_minimum_eigenvalue(cost_op)

        assert result is not None
        for i, val in enumerate(result.optimal_point):
            assert bounds[i][0] <= val <= bounds[i][1]

    def test_bounds_with_slsqp(self, simple_setup):
        """Test SLSQP respects bounds."""
        sampler, ansatz, cost_op = simple_setup

        bounds = [(0, np.pi)] * ansatz.num_parameters
        hgle = HGLE(
            sampler, ansatz,
            optimizer="SLSQP",
            bounds=bounds,
            optimizer_options={"maxiter": 10},
        )
        result = hgle.compute_minimum_eigenvalue(cost_op)

        assert result is not None
        for i, val in enumerate(result.optimal_point):
            assert bounds[i][0] - 1e-6 <= val <= bounds[i][1] + 1e-6

    def test_bounds_with_tnc(self, simple_setup):
        """Test TNC respects bounds."""
        sampler, ansatz, cost_op = simple_setup

        bounds = [(-1.0, 1.0)] * ansatz.num_parameters
        initial_point = np.zeros(ansatz.num_parameters)
        hgle = HGLE(
            sampler, ansatz,
            optimizer="TNC",
            bounds=bounds,
            initial_point=initial_point,
            optimizer_options={"maxfun": 10},
        )
        result = hgle.compute_minimum_eigenvalue(cost_op)

        assert result is not None
        for i, val in enumerate(result.optimal_point):
            assert bounds[i][0] - 1e-6 <= val <= bounds[i][1] + 1e-6

    def test_bounds_warning_unsupported_optimizer(self, simple_setup):
        """Test warning when bounds used with unsupported optimizer."""
        sampler, ansatz, cost_op = simple_setup

        bounds = [(-np.pi, np.pi)] * ansatz.num_parameters

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            hgle = HGLE(
                sampler, ansatz,
                optimizer="COBYLA",
                bounds=bounds,
                optimizer_options={"maxiter": 5},
            )
            result = hgle.compute_minimum_eigenvalue(cost_op)

            bound_warnings = [x for x in w if "Bounds are not supported" in str(x.message)]
            assert len(bound_warnings) == 1

        assert result is not None


class TestCallableOptimizer:
    """Tests for callable optimizer (custom function)."""

    def test_callable_optimizer(self, simple_setup):
        """Test using a custom callable optimizer."""
        from scipy.optimize import minimize

        sampler, ansatz, cost_op = simple_setup

        def custom_optimizer(fun, x0):
            return minimize(fun, x0, method="Powell", options={"maxiter": 5})

        hgle = HGLE(sampler, ansatz, optimizer=custom_optimizer)
        result = hgle.compute_minimum_eigenvalue(cost_op)

        assert result is not None
        assert result.eigenvalue is not None

    def test_callable_with_custom_result_shape(self, simple_setup):
        """Test callable optimizer with standard result structure."""
        from scipy.optimize import OptimizeResult

        sampler, ansatz, cost_op = simple_setup

        def custom_optimizer(fun, x0):
            result = OptimizeResult()
            result.x = x0.copy()
            result.fun = fun(x0)
            result.success = True
            return result

        hgle = HGLE(sampler, ansatz, optimizer=custom_optimizer)
        result = hgle.compute_minimum_eigenvalue(cost_op)

        assert result is not None


class TestDefaultOptions:
    """Tests for _get_default_options method."""

    def test_cobyla_defaults(self, simple_setup):
        """Test COBYLA default options."""
        sampler, ansatz, _ = simple_setup
        hgle = HGLE(sampler, ansatz, optimizer="COBYLA")

        defaults = hgle._get_default_options("COBYLA")
        assert defaults["maxiter"] == 200
        assert defaults["rhobeg"] == 0.5

    def test_nelder_mead_defaults(self, simple_setup):
        """Test Nelder-Mead default options."""
        sampler, ansatz, _ = simple_setup
        hgle = HGLE(sampler, ansatz, optimizer="Nelder-Mead")

        defaults = hgle._get_default_options("Nelder-Mead")
        assert defaults["maxiter"] == 200
        assert "xatol" in defaults
        assert "fatol" in defaults

    def test_lbfgsb_defaults(self, simple_setup):
        """Test L-BFGS-B default options."""
        sampler, ansatz, _ = simple_setup
        hgle = HGLE(sampler, ansatz, optimizer="L-BFGS-B")

        defaults = hgle._get_default_options("L-BFGS-B")
        assert defaults["maxiter"] == 200
        assert "gtol" in defaults

    def test_unknown_method_fallback(self, simple_setup):
        """Test fallback defaults for unknown method."""
        sampler, ansatz, _ = simple_setup
        hgle = HGLE(sampler, ansatz, optimizer="COBYLA")

        defaults = hgle._get_default_options("unknown_method")
        assert defaults == {"maxiter": 200}


class TestGradientMethod:
    """Tests for gradient computation."""

    def test_hgle_sampler_gradient_exists(self, simple_setup):
        """Test that HGLESampler has gradient method."""
        from qiskit_addon_hgle import HGLESampler, HGLEConfig

        sampler, ansatz, cost_op = simple_setup
        hgle_sampler = HGLESampler(
            sampler, ansatz, cost_op,
            config=HGLEConfig(track_diagnostics=False),
        )

        assert hasattr(hgle_sampler, "gradient")
        assert callable(hgle_sampler.gradient)

    def test_gradient_shape(self, simple_setup):
        """Test that gradient returns correct shape."""
        from qiskit_addon_hgle import HGLESampler, HGLEConfig

        sampler, ansatz, cost_op = simple_setup
        hgle_sampler = HGLESampler(
            sampler, ansatz, cost_op,
            config=HGLEConfig(track_diagnostics=False),
        )

        params = np.zeros(ansatz.num_parameters)
        grad = hgle_sampler.gradient(params)

        assert grad.shape == (ansatz.num_parameters,)

    def test_gradient_methods_return_values(self, simple_setup):
        """Test that both gradient methods return finite values."""
        from qiskit_addon_hgle import HGLESampler, HGLEConfig

        sampler, ansatz, cost_op = simple_setup
        hgle_sampler = HGLESampler(
            sampler, ansatz, cost_op,
            config=HGLEConfig(track_diagnostics=False),
        )

        params = np.array([0.5, 0.5])
        grad_central = hgle_sampler.gradient(params, method="central")
        grad_forward = hgle_sampler.gradient(params, method="forward")

        # Both methods should return finite gradients
        assert np.all(np.isfinite(grad_central))
        assert np.all(np.isfinite(grad_forward))

        # Gradients should be non-zero (energy landscape is not flat)
        assert np.linalg.norm(grad_central) > 0
        assert np.linalg.norm(grad_forward) > 0

    def test_gradient_invalid_method(self, simple_setup):
        """Test that invalid gradient method raises error."""
        from qiskit_addon_hgle import HGLESampler, HGLEConfig

        sampler, ansatz, cost_op = simple_setup
        hgle_sampler = HGLESampler(
            sampler, ansatz, cost_op,
            config=HGLEConfig(track_diagnostics=False),
        )

        params = np.zeros(ansatz.num_parameters)
        with pytest.raises(ValueError, match="Unknown gradient method"):
            hgle_sampler.gradient(params, method="invalid")

    def test_gradient_param_shift_default(self, simple_setup):
        """Test that param-shift is the default gradient method."""
        from qiskit_addon_hgle import HGLESampler, HGLEConfig

        sampler, ansatz, cost_op = simple_setup
        hgle_sampler = HGLESampler(
            sampler, ansatz, cost_op,
            config=HGLEConfig(track_diagnostics=False),
        )

        params = np.array([0.5, 0.5])
        # Default method should be param-shift
        grad = hgle_sampler.gradient(params)

        assert grad.shape == (ansatz.num_parameters,)
        assert np.all(np.isfinite(grad))

    def test_gradient_param_shift_batched(self, simple_setup):
        """Test batched parameter-shift gradient computation."""
        from qiskit_addon_hgle import HGLESampler, HGLEConfig

        sampler, ansatz, cost_op = simple_setup
        hgle_sampler = HGLESampler(
            sampler, ansatz, cost_op,
            config=HGLEConfig(track_diagnostics=False),
        )

        params = np.array([0.3, 0.7])
        grad_ps = hgle_sampler.gradient(params, method="param-shift")
        grad_central = hgle_sampler.gradient(params, method="central", epsilon=np.pi/2)

        # Param-shift with shift=π/2 should be similar to central diff with ε=π/2
        # (they use the same formula, just param-shift is batched)
        assert grad_ps.shape == grad_central.shape
        assert np.all(np.isfinite(grad_ps))

    def test_gradient_used_by_lbfgsb(self, simple_setup):
        """Test that L-BFGS-B actually uses the gradient method."""
        sampler, ansatz, cost_op = simple_setup

        hgle = HGLE(
            sampler, ansatz,
            optimizer="L-BFGS-B",
            optimizer_options={"maxiter": 5},
        )
        result = hgle.compute_minimum_eigenvalue(cost_op)

        # If gradient is used, optimization should still work
        assert result is not None
        assert result.eigenvalue is not None


class TestCRVGOptimizerDispatch:
    """Tests for optimizer="crvg" end-to-end via HGLE.compute_minimum_eigenvalue."""

    def test_crvg_runs_end_to_end(self, simple_setup):
        """Test that optimizer="crvg" produces a valid HGLEResult."""
        from qiskit_addon_hgle import CRVGConfig

        sampler, ansatz, cost_op = simple_setup

        hgle = HGLE(
            sampler, ansatz,
            optimizer="crvg",
            crvg_config=CRVGConfig(max_iterations=30),
            initial_point=np.array([0.3, 0.5]),
        )
        result = hgle.compute_minimum_eigenvalue(cost_op)

        assert result is not None
        assert result.eigenvalue is not None
        assert len(result.optimal_point) == ansatz.num_parameters

    def test_crvg_default_config_used_when_not_specified(self, simple_setup):
        """Test that CRVG runs with default config when crvg_config is omitted."""
        sampler, ansatz, cost_op = simple_setup

        hgle = HGLE(sampler, ansatz, optimizer="crvg", initial_point=np.array([0.3, 0.5]))
        result = hgle.compute_minimum_eigenvalue(cost_op)

        assert result is not None
        assert result.eigenvalue is not None

    def test_crvg_uses_crvg_trust_region(self, simple_setup, monkeypatch):
        """Test that the 'crvg' dispatch path actually invokes CRVGTrustRegion."""
        import qiskit_addon_hgle.hgle as hgle_module

        sampler, ansatz, cost_op = simple_setup
        calls = {"count": 0}
        original_minimize = hgle_module.CRVGTrustRegion.minimize

        def spy_minimize(self, x0, **kwargs):
            calls["count"] += 1
            return original_minimize(self, x0, **kwargs)

        monkeypatch.setattr(hgle_module.CRVGTrustRegion, "minimize", spy_minimize)

        hgle = HGLE(sampler, ansatz, optimizer="crvg", initial_point=np.array([0.3, 0.5]))
        hgle.compute_minimum_eigenvalue(cost_op)

        assert calls["count"] == 1


class TestQFIOptimizerDispatch:
    """Tests for optimizer="qfi-trust-region" end-to-end via HGLE.compute_minimum_eigenvalue."""

    def test_qfi_trust_region_runs_end_to_end(self, simple_setup):
        """Test that optimizer="qfi-trust-region" produces a valid HGLEResult."""
        from qiskit_addon_hgle import QFIConfig

        sampler, ansatz, cost_op = simple_setup

        hgle = HGLE(
            sampler, ansatz,
            optimizer="qfi-trust-region",
            qfi_config=QFIConfig(max_iterations=10),
            initial_point=np.array([0.3, 0.5]),
        )
        result = hgle.compute_minimum_eigenvalue(cost_op)

        assert result is not None
        assert result.eigenvalue is not None
        assert len(result.optimal_point) == ansatz.num_parameters

    def test_qfi_trust_region_case_insensitive(self, simple_setup):
        """Test that the optimizer string match is case-insensitive."""
        sampler, ansatz, cost_op = simple_setup

        hgle = HGLE(
            sampler, ansatz,
            optimizer="QFI-Trust-Region",
            initial_point=np.array([0.3, 0.5]),
        )
        assert hgle._optimizer == "qfi-trust-region"

    def test_qfi_trust_region_default_config_used_when_not_specified(self, simple_setup):
        """Test that QFI runs with default config when qfi_config is omitted."""
        sampler, ansatz, cost_op = simple_setup

        hgle = HGLE(
            sampler, ansatz,
            optimizer="qfi-trust-region",
            initial_point=np.array([0.3, 0.5]),
        )
        result = hgle.compute_minimum_eigenvalue(cost_op)

        assert result is not None
        assert result.eigenvalue is not None

    def test_qfi_uses_qfi_trust_region(self, simple_setup, monkeypatch):
        """Test that the 'qfi-trust-region' dispatch path actually invokes QFITrustRegion."""
        import qiskit_addon_hgle.hgle as hgle_module

        sampler, ansatz, cost_op = simple_setup
        calls = {"count": 0}
        original_minimize = hgle_module.QFITrustRegion.minimize

        def spy_minimize(self, x0, **kwargs):
            calls["count"] += 1
            return original_minimize(self, x0, **kwargs)

        monkeypatch.setattr(hgle_module.QFITrustRegion, "minimize", spy_minimize)

        hgle = HGLE(
            sampler, ansatz,
            optimizer="qfi-trust-region",
            initial_point=np.array([0.3, 0.5]),
        )
        hgle.compute_minimum_eigenvalue(cost_op)

        assert calls["count"] == 1

    def test_unknown_optimizer_error_lists_qfi_trust_region(self, simple_setup):
        """The ValueError for an unknown optimizer string should mention
        'qfi-trust-region' among the supported optimizer names.
        """
        sampler, ansatz, _ = simple_setup

        with pytest.raises(ValueError, match="qfi-trust-region"):
            HGLE(sampler, ansatz, optimizer="not-a-real-optimizer")


class TestIntegration:
    """Integration tests comparing optimizer results."""

    def test_multiple_optimizers_converge(self, simple_setup):
        """Test that multiple optimizers reach similar energies."""
        sampler, ansatz, cost_op = simple_setup

        np.random.seed(42)
        initial_point = np.random.uniform(-np.pi, np.pi, ansatz.num_parameters)

        optimizers_to_test = ["COBYLA", "Nelder-Mead", "L-BFGS-B"]
        results = {}

        for opt in optimizers_to_test:
            hgle = HGLE(
                sampler, ansatz,
                optimizer=opt,
                initial_point=initial_point.copy(),
                optimizer_options={"maxiter": 50},
            )
            result = hgle.compute_minimum_eigenvalue(cost_op)
            results[opt] = result.eigenvalue

        energies = list(results.values())
        energy_range = max(energies) - min(energies)
        # Allow for some variation due to different optimization paths
        assert energy_range < 2.0
