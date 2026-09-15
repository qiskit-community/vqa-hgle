"""Tests for AdaptiveHGLE."""

import warnings

import numpy as np
import pytest
from qiskit.circuit.library import QAOAAnsatz
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import SparsePauliOp

from qiskit_addon_hgle.adaptive import (
    AdaptiveConfig,
    AdaptiveHGLE,
    CELAdaptiveHGLE,
    CELConfig,
    CELRetuneConfig,
    run_with_cel_retuning,
)
from qiskit_addon_hgle.qfi_trust_region import QFIConfig, QFITrustRegion
from qiskit_addon_hgle.utils import labs_hamiltonian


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


class TestAdaptiveConfig:
    """Tests for AdaptiveConfig."""

    def test_default_values(self):
        """Test default configuration values."""
        config = AdaptiveConfig()

        assert config.threshold_standard == 0.5
        assert config.threshold_tuned == 0.35
        assert config.threshold_aggressive == 0.25
        assert config.n_pilot_samples == 512

    def test_custom_values(self):
        """Test custom configuration values."""
        config = AdaptiveConfig(
            threshold_standard=0.6,
            n_pilot_samples=1024,
        )

        assert config.threshold_standard == 0.6
        assert config.n_pilot_samples == 1024


class TestAdaptiveHGLE:
    """Tests for AdaptiveHGLE class."""

    @pytest.fixture
    def simple_setup(self):
        """Create a simple test setup."""
        cost_op = create_test_problem(3)
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()
        return sampler, ansatz, cost_op

    def test_creation(self, simple_setup):
        """Test creating an AdaptiveHGLE."""
        sampler, ansatz, cost_op = simple_setup

        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op)

        assert not adaptive.is_initialized
        assert adaptive.pilot_diagnostics is None
        assert adaptive.selected_regime is None

    def test_auto_initialization(self, simple_setup):
        """Test that first call triggers initialization."""
        sampler, ansatz, cost_op = simple_setup
        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op)

        params = np.array([0.5, 0.5])
        adaptive(params)

        assert adaptive.is_initialized
        assert adaptive.pilot_diagnostics is not None
        assert adaptive.selected_regime is not None

    def test_regime_selection(self, simple_setup):
        """Test that a regime is selected."""
        sampler, ansatz, cost_op = simple_setup
        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op)

        params = np.array([0.5, 0.5])
        adaptive(params)

        assert adaptive.selected_regime in ["standard", "tuned", "aggressive", "alternative"]

    def test_callable_interface(self, simple_setup):
        """Test using AdaptiveHGLE as a callable."""
        sampler, ansatz, cost_op = simple_setup
        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op)

        params = np.array([0.5, 0.5])
        energy = adaptive(params)

        assert isinstance(energy, float)

    def test_evaluate_method(self, simple_setup):
        """Test the evaluate method."""
        sampler, ansatz, cost_op = simple_setup
        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op)

        params = np.array([0.5, 0.5])
        result = adaptive.evaluate(params)

        assert result is not None
        assert hasattr(result, "energy")

    def test_reset(self, simple_setup):
        """Test resetting AdaptiveHGLE."""
        sampler, ansatz, cost_op = simple_setup
        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op)

        adaptive(np.array([0.5, 0.5]))
        assert adaptive.is_initialized

        adaptive.reset()

        assert not adaptive.is_initialized
        assert adaptive.pilot_diagnostics is None
        assert adaptive.selected_regime is None

    def test_eval_count(self, simple_setup):
        """Test evaluation counting."""
        sampler, ansatz, cost_op = simple_setup
        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op)

        adaptive(np.array([0.5, 0.5]))
        adaptive(np.array([0.7, 0.7]))

        assert adaptive.eval_count == 2

    def test_history(self, simple_setup):
        """Test history tracking."""
        sampler, ansatz, cost_op = simple_setup
        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op)

        adaptive(np.array([0.5, 0.5]))
        adaptive(np.array([0.7, 0.7]))

        assert len(adaptive.history) == 2

    def test_config_property(self, simple_setup):
        """Test config property."""
        sampler, ansatz, cost_op = simple_setup
        config = AdaptiveConfig(n_pilot_samples=256)
        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op, config=config)

        assert adaptive.config.n_pilot_samples == 256

    def test_hgle_sampler_created(self, simple_setup):
        """Test that HGLESampler is created after initialization."""
        sampler, ansatz, cost_op = simple_setup
        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op)

        assert adaptive.hgle_sampler is None

        adaptive(np.array([0.5, 0.5]))

        assert adaptive.hgle_sampler is not None


class TestAdaptiveHGLEWithOptimizer:
    """Tests for using AdaptiveHGLE with scipy optimizer."""

    def test_with_cobyla(self):
        """Test using AdaptiveHGLE with COBYLA optimizer."""
        from scipy.optimize import minimize

        cost_op = create_test_problem(3)
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()

        adaptive = AdaptiveHGLE(
            sampler,
            ansatz,
            cost_op,
            config=AdaptiveConfig(n_pilot_samples=256),
        )

        x0 = np.array([0.5, 0.5])
        result = minimize(adaptive, x0, method="COBYLA", options={"maxiter": 10})

        assert result.x is not None
        assert adaptive.is_initialized


class TestAdaptiveHGLEMultiFidelity:
    """Test AdaptiveHGLE with multi-fidelity compression."""

    def test_use_multi_fidelity_flag(self):
        """use_multi_fidelity=True should use AdaptiveMultiFidelityCompression."""
        from qiskit_addon_hgle import AdaptiveConfig, AdaptiveMultiFidelityConfig
        from qiskit_addon_hgle.strategies.multi_fidelity import AdaptiveMultiFidelityCompression

        config = AdaptiveConfig(
            use_multi_fidelity=True,
            multi_fidelity_config=AdaptiveMultiFidelityConfig(
                initial_weights=(0.4, 0.3, 0.3),
            ),
        )

        # Build the test infrastructure
        import numpy as np
        from qiskit.circuit.library import QAOAAnsatz
        from qiskit.primitives import StatevectorSampler
        from qiskit.quantum_info import SparsePauliOp

        n_qubits = 4
        cost_op = SparsePauliOp.from_list([
            ("IIII", 2.0),
            ("ZZII", -0.5),
            ("IZZI", -0.5),
            ("IIZZ", -0.5),
            ("ZIIZ", -0.5),
        ])
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()

        from qiskit_addon_hgle import AdaptiveHGLE
        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op, config=config)

        params = np.array([0.5, 0.5])
        _ = adaptive.evaluate(params)

        # Check that multi-fidelity strategy is used
        assert isinstance(adaptive._hgle_sampler._strategy, AdaptiveMultiFidelityCompression)

    def test_multi_fidelity_weights_evolve(self):
        """Weights should evolve when using multi-fidelity with AdaptiveHGLE."""
        from qiskit_addon_hgle import AdaptiveConfig, AdaptiveMultiFidelityConfig

        config = AdaptiveConfig(
            use_multi_fidelity=True,
            multi_fidelity_config=AdaptiveMultiFidelityConfig(
                initial_weights=(0.5, 0.3, 0.2),
                total_budget=10,
            ),
        )

        import numpy as np
        from qiskit.circuit.library import QAOAAnsatz
        from qiskit.primitives import StatevectorSampler
        from qiskit.quantum_info import SparsePauliOp

        n_qubits = 4
        cost_op = SparsePauliOp.from_list([
            ("IIII", 2.0),
            ("ZZII", -0.5),
            ("IZZI", -0.5),
            ("IIZZ", -0.5),
            ("ZIIZ", -0.5),
        ])
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()

        from qiskit_addon_hgle import AdaptiveHGLE
        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op, config=config)

        params = np.array([0.5, 0.5])
        _ = adaptive.evaluate(params)

        initial_weights = adaptive._hgle_sampler._strategy.weights

        # Run several evaluations with context updates
        for i in range(5):
            adaptive._hgle_sampler._strategy.set_context(iteration=i, total_budget=10)
            _ = adaptive.evaluate(params + np.random.randn(2) * 0.1)

        final_weights = adaptive._hgle_sampler._strategy.weights

        # Weights should change over iterations
        assert initial_weights != final_weights

    def _build_adaptive(self, config):
        """Build a small AdaptiveHGLE instance for direct _tuned_config testing."""
        cost_op = SparsePauliOp.from_list([
            ("IIII", 2.0),
            ("ZZII", -0.5),
            ("IZZI", -0.5),
            ("IIZZ", -0.5),
            ("ZIIZ", -0.5),
        ])
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()
        return AdaptiveHGLE(sampler, ansatz, cost_op, config=config)

    def test_tuned_config_low_wcs_sharpens_tau_boltzmann(self):
        """Low WCS should override tau_boltzmann in the multi-fidelity tuned regime."""
        from qiskit_addon_hgle import AdaptiveMultiFidelityConfig
        from qiskit_addon_hgle.diagnostics import HESDiagnostics

        config = AdaptiveConfig(
            use_multi_fidelity=True,
            multi_fidelity_config=AdaptiveMultiFidelityConfig(tau_boltzmann=1.0),
        )
        adaptive = self._build_adaptive(config)
        adaptive._pilot_diagnostics = HESDiagnostics(
            eds=0.5, scs=0.5, wcs=0.2, sss=0.5, hes=0.4
        )

        _, strategy = adaptive._tuned_config()

        assert strategy.tau_boltzmann == pytest.approx(0.5)

    def test_tuned_config_normal_wcs_keeps_configured_tau_boltzmann(self):
        """tau_boltzmann should stay at the configured value when WCS is not low."""
        from qiskit_addon_hgle import AdaptiveMultiFidelityConfig
        from qiskit_addon_hgle.diagnostics import HESDiagnostics

        config = AdaptiveConfig(
            use_multi_fidelity=True,
            multi_fidelity_config=AdaptiveMultiFidelityConfig(tau_boltzmann=1.0),
        )
        adaptive = self._build_adaptive(config)
        adaptive._pilot_diagnostics = HESDiagnostics(
            eds=0.5, scs=0.5, wcs=0.8, sss=0.5, hes=0.4
        )

        _, strategy = adaptive._tuned_config()

        assert strategy.tau_boltzmann == pytest.approx(1.0)


def _ry_ansatz_and_hamiltonian(n_qubits: int):
    """Native-gate VQE-style ansatz + ring-ZZ Hamiltonian.

    One RY per qubit, no shared angles across gates -- satisfies
    QFITrustRegion's single-sinusoid-per-axis assumption, unlike QAOA's
    shared mixer/cost angles.
    """
    from qiskit.circuit import Parameter, QuantumCircuit

    ansatz = QuantumCircuit(n_qubits)
    thetas = [Parameter(f"theta{i}") for i in range(n_qubits)]
    for i in range(n_qubits):
        ansatz.ry(thetas[i], i)
    for i in range(n_qubits):
        ansatz.cz(i, (i + 1) % n_qubits)

    cost_op = create_test_problem(n_qubits)
    return ansatz, cost_op


class TestCELConfig:
    """Tests for CELConfig."""

    def test_default_values(self):
        config = CELConfig()

        assert config.ema_beta == pytest.approx(0.3)
        assert config.trigger_ratio is None
        assert config.baseline_calls == 5
        assert config.min_calls_before_trigger == 10
        assert config.floor == pytest.approx(1e-3)

    def test_custom_values(self):
        config = CELConfig(ema_beta=0.5, trigger_ratio=2.0, baseline_calls=3)

        assert config.ema_beta == pytest.approx(0.5)
        assert config.trigger_ratio == pytest.approx(2.0)
        assert config.baseline_calls == 3


class TestCELAdaptiveHGLE:
    """Tests for CELAdaptiveHGLE."""

    def test_tracks_cel_history_on_real_evaluations(self):
        """Every real __call__ should append one CEL value."""
        cost_op = create_test_problem(3)
        ansatz, cost_op = _ry_ansatz_and_hamiltonian(3)
        sampler = StatevectorSampler()

        adaptive = CELAdaptiveHGLE(
            sampler, ansatz, cost_op, config=AdaptiveConfig(n_pilot_samples=64)
        )

        rng = np.random.default_rng(0)
        for _ in range(6):
            adaptive(rng.uniform(-np.pi, np.pi, 3))

        assert len(adaptive.cel_history) == 6
        assert all(v >= 0.0 for v in adaptive.cel_history)
        assert adaptive.cel_ema is not None

    def test_baseline_set_after_baseline_calls(self):
        ansatz, cost_op = _ry_ansatz_and_hamiltonian(3)
        sampler = StatevectorSampler()
        cel_config = CELConfig(baseline_calls=3)

        adaptive = CELAdaptiveHGLE(
            sampler, ansatz, cost_op,
            config=AdaptiveConfig(n_pilot_samples=64),
            cel_config=cel_config,
        )

        rng = np.random.default_rng(1)
        assert adaptive.cel_baseline is None
        adaptive(rng.uniform(-np.pi, np.pi, 3))
        adaptive(rng.uniform(-np.pi, np.pi, 3))
        assert adaptive.cel_baseline is None
        adaptive(rng.uniform(-np.pi, np.pi, 3))
        assert adaptive.cel_baseline is not None

    def test_never_triggers_when_trigger_ratio_none(self):
        ansatz, cost_op = _ry_ansatz_and_hamiltonian(3)
        sampler = StatevectorSampler()
        adaptive = CELAdaptiveHGLE(
            sampler, ansatz, cost_op,
            config=AdaptiveConfig(n_pilot_samples=64),
            cel_config=CELConfig(trigger_ratio=None),
        )

        rng = np.random.default_rng(2)
        for _ in range(20):
            adaptive(rng.uniform(-np.pi, np.pi, 3))

        assert adaptive.triggered is False

    def test_triggers_when_ema_crosses_ratio_times_baseline(self):
        """Force a trigger by feeding a fixed CEL sequence directly into
        _update_cel via a stub evaluation, isolating the trigger arithmetic
        from the actual sampler-derived CEL value.
        """
        ansatz, cost_op = _ry_ansatz_and_hamiltonian(3)
        sampler = StatevectorSampler()
        adaptive = CELAdaptiveHGLE(
            sampler, ansatz, cost_op,
            config=AdaptiveConfig(n_pilot_samples=64),
            cel_config=CELConfig(
                trigger_ratio=2.0,
                baseline_calls=2,
                min_calls_before_trigger=2,
                ema_beta=1.0,
            ),
        )

        adaptive._compute_cel = lambda evaluation: 1.0
        for _ in range(2):
            adaptive._update_cel(evaluation=None)
        assert adaptive.triggered is False

        adaptive._compute_cel = lambda evaluation: 10.0
        adaptive._update_cel(evaluation=None)
        assert adaptive.triggered is True

    def test_reset_clears_cel_state(self):
        ansatz, cost_op = _ry_ansatz_and_hamiltonian(3)
        sampler = StatevectorSampler()
        adaptive = CELAdaptiveHGLE(
            sampler, ansatz, cost_op, config=AdaptiveConfig(n_pilot_samples=64)
        )

        rng = np.random.default_rng(3)
        for _ in range(6):
            adaptive(rng.uniform(-np.pi, np.pi, 3))
        assert len(adaptive.cel_history) > 0

        adaptive.reset()

        assert adaptive.cel_history == []
        assert adaptive.cel_ema is None
        assert adaptive.cel_baseline is None
        assert adaptive.triggered is False
        assert adaptive.is_initialized is False

    def test_with_cobyla(self):
        """CELAdaptiveHGLE should be usable as a drop-in scipy objective,
        same as AdaptiveHGLE."""
        from scipy.optimize import minimize

        ansatz, cost_op = _ry_ansatz_and_hamiltonian(3)
        sampler = StatevectorSampler()
        adaptive = CELAdaptiveHGLE(
            sampler, ansatz, cost_op, config=AdaptiveConfig(n_pilot_samples=64)
        )

        x0 = np.array([0.5, 0.5, 0.5])
        result = minimize(adaptive, x0, method="COBYLA", options={"maxiter": 10})

        assert result.x is not None
        assert len(adaptive.cel_history) > 0

    def test_higher_order_hamiltonian_does_not_crash(self):
        """LABS-style 4-body Hamiltonians make HGLESampler._edges a
        length-mismatched subset of _interactions/_coefficients (only the
        2-body terms). _compute_cel must detect the higher-order sampler
        and reconstruct energies via build_higher_order_features/
        _interactions instead of build_ising_features/_edges, rather than
        feeding mismatched-length arrays into np.dot.
        """
        from qiskit.circuit.library import efficient_su2

        n = 6
        cost_op = labs_hamiltonian(n=n)
        ansatz = efficient_su2(n, reps=2)
        sampler = StatevectorSampler()

        adaptive = CELAdaptiveHGLE(
            sampler, ansatz, cost_op,
            config=AdaptiveConfig(n_pilot_samples=64),
            cel_config=CELConfig(trigger_ratio=1.5),
        )

        rng = np.random.default_rng(0)
        x0 = rng.uniform(0, 2 * np.pi, ansatz.num_parameters)
        for i in range(10):
            adaptive(x0 + 0.01 * i)

        assert adaptive.hgle_sampler._is_higher_order is True
        assert len(adaptive.cel_history) == 10
        assert all(v >= 0.0 for v in adaptive.cel_history)
        assert adaptive.cel_ema is not None

    def test_higher_order_cel_matches_manual_reconstruction(self):
        """The CEL value for a higher-order evaluation should match a
        direct build_higher_order_features reconstruction, confirming the
        fix isn't just "doesn't crash" but uses the correct feature builder.
        """
        from qiskit.circuit.library import efficient_su2

        from qiskit_addon_hgle.features_higher_order import build_higher_order_features

        n = 5
        cost_op = labs_hamiltonian(n=n)
        ansatz = efficient_su2(n, reps=2)
        sampler = StatevectorSampler()

        adaptive = CELAdaptiveHGLE(
            sampler, ansatz, cost_op, config=AdaptiveConfig(n_pilot_samples=64)
        )

        rng = np.random.default_rng(2)
        x0 = rng.uniform(0, 2 * np.pi, ansatz.num_parameters)
        adaptive(x0)

        evaluation = adaptive.hgle_sampler._history[-1]
        _, energies = build_higher_order_features(
            evaluation.counts,
            adaptive.hgle_sampler._interactions,
            adaptive.hgle_sampler._coefficients,
        )
        e_std = float(np.std(energies))
        scale = max(e_std, adaptive.cel_config.floor)
        expected_cel = abs(evaluation.energy - evaluation.raw_mean_energy) / scale

        assert adaptive.cel_history[-1] == pytest.approx(expected_cel)


class TestCELRetuneConfig:
    """Tests for CELRetuneConfig."""

    def test_default_values(self):
        config = CELRetuneConfig()

        assert isinstance(config.cel_config, CELConfig)
        assert config.cel_config.trigger_ratio is None
        assert config.max_retunes == 5

    def test_independent_cel_config_instances(self):
        """Two default CELRetuneConfig instances must not share one
        mutable CELConfig object (the default_factory should prevent
        the classic mutable-dataclass-default bug)."""
        a = CELRetuneConfig()
        b = CELRetuneConfig()

        assert a.cel_config is not b.cel_config


class TestRunWithCelRetuning:
    """Tests for run_with_cel_retuning."""

    def _make_chunk_factory(self, ansatz, cost_op, n_qubits, retune_cfg, max_iterations):
        def make_chunk():
            sampler = StatevectorSampler()
            adaptive = CELAdaptiveHGLE(
                sampler, ansatz, cost_op,
                config=AdaptiveConfig(n_pilot_samples=64),
                cel_config=retune_cfg.cel_config,
            )
            qfi_cfg = QFIConfig(
                max_iterations=max_iterations,
                stop_callback=lambda: adaptive.triggered,
            )
            opt = QFITrustRegion(adaptive, n_params=n_qubits, config=qfi_cfg, ansatz=ansatz)
            return adaptive, opt

        return make_chunk

    def test_single_chunk_when_trigger_disabled(self):
        """trigger_ratio=None should degenerate to exactly one chunk, no
        retunes -- run_with_cel_retuning must not chunk/restart on its own
        when CEL triggering is off."""
        from qiskit_addon_hgle import QFIConfig, QFITrustRegion

        ansatz, cost_op = _ry_ansatz_and_hamiltonian(3)
        retune_cfg = CELRetuneConfig(cel_config=CELConfig(trigger_ratio=None))
        make_chunk = self._make_chunk_factory(ansatz, cost_op, 3, retune_cfg, max_iterations=20)

        x0 = np.array([0.4, 0.4, 0.4])
        result = run_with_cel_retuning(make_chunk, x0, retune_cfg)

        assert result.n_chunks == 1
        assert result.n_retunes == 0
        assert len(result.chunk_results) == 1

    def test_forced_trigger_produces_multiple_chunks(self):
        """A trivially-crossable trigger_ratio should force at least one
        retune, each chunk seeded from the previous chunk's optimal_params,
        and the loop should stop once max_retunes is hit (since a
        trivial trigger fires on essentially every chunk)."""
        from qiskit_addon_hgle import QFIConfig, QFITrustRegion

        ansatz, cost_op = _ry_ansatz_and_hamiltonian(3)
        retune_cfg = CELRetuneConfig(
            cel_config=CELConfig(
                trigger_ratio=1.0000001,
                baseline_calls=2,
                min_calls_before_trigger=2,
                ema_beta=1.0,
            ),
            max_retunes=3,
        )
        make_chunk = self._make_chunk_factory(ansatz, cost_op, 3, retune_cfg, max_iterations=10)

        x0 = np.array([0.4, 0.4, 0.4])
        result = run_with_cel_retuning(make_chunk, x0, retune_cfg)

        assert result.n_retunes >= 1
        assert result.n_retunes <= retune_cfg.max_retunes
        # A chunk that converges without triggering ends the loop on that
        # same chunk (n_chunks == n_retunes + 1); a chunk that triggers but
        # hits max_retunes ends the loop on that same triggering chunk too
        # (n_chunks == n_retunes exactly, not +1 -- there is no extra
        # "final" chunk after the cap is reached).
        assert result.n_chunks == result.n_retunes or result.n_chunks == result.n_retunes + 1
        if result.n_retunes == retune_cfg.max_retunes:
            assert result.converged is False
            assert result.n_chunks == result.n_retunes

    def test_max_retunes_cap_is_respected(self):
        """With a trigger that fires on essentially every chunk, the loop
        must stop at exactly max_retunes retunes, not run forever."""
        from qiskit_addon_hgle import QFIConfig, QFITrustRegion

        ansatz, cost_op = _ry_ansatz_and_hamiltonian(3)
        retune_cfg = CELRetuneConfig(
            cel_config=CELConfig(
                trigger_ratio=1.0000001,
                baseline_calls=2,
                min_calls_before_trigger=2,
                ema_beta=1.0,
            ),
            max_retunes=2,
        )
        make_chunk = self._make_chunk_factory(ansatz, cost_op, 3, retune_cfg, max_iterations=10)

        x0 = np.array([0.4, 0.4, 0.4])
        result = run_with_cel_retuning(make_chunk, x0, retune_cfg)

        assert result.n_retunes <= 2
        assert result.n_chunks <= 3
        if result.n_retunes == 2:
            assert result.converged is False

    def test_chunks_chain_from_previous_optimal_params(self):
        """Each subsequent chunk should be seeded from the prior chunk's
        optimal_params, not restarted from the original x0 -- verified by
        monkeypatching QFITrustRegion.minimize to record its x0 argument."""
        from qiskit_addon_hgle import QFIConfig, QFITrustRegion

        ansatz, cost_op = _ry_ansatz_and_hamiltonian(3)
        retune_cfg = CELRetuneConfig(
            cel_config=CELConfig(
                trigger_ratio=1.0000001,
                baseline_calls=2,
                min_calls_before_trigger=2,
                ema_beta=1.0,
            ),
            max_retunes=2,
        )

        seen_x0s = []
        real_minimize = QFITrustRegion.minimize

        def recording_minimize(self, x0, **kwargs):
            seen_x0s.append(np.array(x0))
            return real_minimize(self, x0, **kwargs)

        make_chunk = self._make_chunk_factory(ansatz, cost_op, 3, retune_cfg, max_iterations=10)

        x0 = np.array([0.4, 0.4, 0.4])
        QFITrustRegion.minimize = recording_minimize
        try:
            result = run_with_cel_retuning(make_chunk, x0, retune_cfg)
        finally:
            QFITrustRegion.minimize = real_minimize

        assert len(seen_x0s) == result.n_chunks
        assert np.allclose(seen_x0s[0], x0)
        for i in range(1, len(seen_x0s)):
            assert np.allclose(seen_x0s[i], result.chunk_results[i - 1].optimal_params)

    def test_fresh_adaptive_and_optimizer_per_chunk(self):
        """chunk_factory must be called once per chunk (fresh CELAdaptiveHGLE
        each time), not reused -- verified by counting factory calls."""
        from qiskit_addon_hgle import QFIConfig, QFITrustRegion

        ansatz, cost_op = _ry_ansatz_and_hamiltonian(3)
        retune_cfg = CELRetuneConfig(
            cel_config=CELConfig(
                trigger_ratio=1.0000001,
                baseline_calls=2,
                min_calls_before_trigger=2,
                ema_beta=1.0,
            ),
            max_retunes=2,
        )

        call_count = [0]
        base_factory = self._make_chunk_factory(ansatz, cost_op, 3, retune_cfg, max_iterations=10)
        seen_adaptives = []

        def counting_factory():
            call_count[0] += 1
            adaptive, opt = base_factory()
            seen_adaptives.append(adaptive)
            return adaptive, opt

        x0 = np.array([0.4, 0.4, 0.4])
        result = run_with_cel_retuning(counting_factory, x0, retune_cfg)

        assert call_count[0] == result.n_chunks
        assert len(set(id(a) for a in seen_adaptives)) == len(seen_adaptives)
