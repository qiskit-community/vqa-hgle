# HGLE Test Suite

This directory contains the test suite for `qiskit-addon-hgle`. Tests are organized by module and functionality.

## Running Tests

```bash
# Run all tests
uv run pytest

# Run with verbose output
uv run pytest -v

# Run specific test file
uv run pytest tests/test_sampler.py

# Run specific test class
uv run pytest tests/test_ansatz_types.py::TestAdaptiveVsStandardHGLE

# Run with coverage report
uv run pytest --cov=qiskit_addon_hgle --cov-report=html
```

## Test Organization

### Unit Tests

| File | Description |
|------|-------------|
| `test_features.py` | Ising feature extraction and feature matrix construction |
| `test_compression.py` | SVD compression and leverage score sampling |
| `test_diagnostics.py` | HES (HGLE Effectiveness Score) computation |
| `test_strategies.py` | Sampling strategies (uniform, leverage-weighted) |
| `test_trust_region.py` | Trust-region optimization loop |
| `test_utils.py` | Utility functions (MaxCut operator, graph utilities) |

### Integration Tests

| File | Description |
|------|-------------|
| `test_sampler.py` | `HGLESampler` class functionality |
| `test_adaptive.py` | `AdaptiveHGLE` auto-configuration |
| `test_hgle.py` | High-level `HGLE` class interface |
| `test_systems.py` | System definitions (MaxCut, MIS) |

### End-to-End Tests

| File | Description |
|------|-------------|
| `test_e2e_maxcut.py` | Full MaxCut optimization pipelines |
| `test_e2e_mis.py` | Full Maximum Independent Set optimization |
| `test_ansatz_types.py` | VQE ansatz compatibility and comparisons |

## Test Categories in `test_ansatz_types.py`

This file validates HGLE's ansatz-agnostic design:

### Ansatz Compatibility
- **`TestEfficientSU2Ansatz`**: EfficientSU2 with RY/RZ rotations
- **`TestTwoLocalAnsatz`**: Configurable TwoLocal circuits
- **`TestRealAmplitudesAnsatz`**: Real-amplitude-only circuits
- **`TestCustomAnsatz`**: User-defined parameterized circuits

### MaxCut with VQE Ansatzes
- **`TestMaxCutWithVQEAnsatz`**: Solving MaxCut using EfficientSU2/RealAmplitudes instead of QAOAAnsatz

### Convergence Tracking
- **`TestEnergyConvergence`**: Validates `energy_history`, `kappa_history`, `hes_history` tracking

### AdaptiveHGLE Validation
- **`TestAdaptiveVsStandardHGLE`**: Compares AdaptiveHGLE regime selection and optimization behavior

## Key Test Fixtures

Defined in `conftest.py`:

```python
@pytest.fixture
def simple_maxcut_problem():
    """3-qubit MaxCut problem with triangle graph."""
    ...


@pytest.fixture
def statevector_sampler():
    """StatevectorSampler for exact simulation."""
    ...
```

## Writing New Tests

1. **Use appropriate fixtures** from `conftest.py`
2. **Follow naming conventions**: `test_<functionality>_<scenario>`
3. **Add docstrings** explaining what the test validates
4. **Use `uv run`** for all pytest commands (uv-managed project)

### Example Test Structure

```python
class TestMyFeature:
    """Tests for MyFeature functionality."""

    def test_basic_usage(self, simple_maxcut_problem):
        """Test basic feature usage with default parameters."""
        cost_op, ansatz = simple_maxcut_problem
        # ... test implementation

    def test_edge_case(self):
        """Test handling of edge case X."""
        # ... test implementation
```

## Test Dependencies

Tests require:
- `pytest` - Test framework
- `pytest-cov` - Coverage reporting
- `qiskit` - Quantum circuits and operators
- `numpy`, `scipy` - Numerical operations

All dependencies are managed via `uv` in `pyproject.toml`.
