# HGLE Tutorials

This directory contains tutorials for using qiskit-addon-hgle.

## Tutorials

| Tutorial | Description |
|----------|-------------|
| [Getting Started](getting_started.md) | Basic introduction to HGLE |
| [Composable Strategies](composable_strategies.md) | Using Warmstart, Surrogate, and other strategies |
| [Trust-Region Optimization](trust_region.md) | Using HGLE with trust-region optimizers |
| [Large Systems](large_systems.md) | Tips for scaling to 12+ qubit systems |

## Prerequisites

```bash
pip install qiskit-addon-hgle
```

For large system tutorials:
```bash
pip install qiskit-aer
```

For surrogate strategy:
```bash
pip install scikit-learn
```

## Quick Start

```python
from qiskit.circuit.library import QAOAAnsatz
from qiskit.primitives import StatevectorSampler
from qiskit_addon_hgle import HGLE

# Create QAOA ansatz for your cost operator
ansatz = QAOAAnsatz(cost_op, reps=2)

# Run HGLE optimization
hgle = HGLE(StatevectorSampler(), ansatz)
result = hgle.compute_minimum_eigenvalue(cost_op)

print(f"Energy: {result.eigenvalue:.4f}")
```

## Additional Resources

- [API Reference](https://qiskit-community.github.io/qiskit-addon-hgle/)
- [Design Document](../../qiskit_addon_hgle_design.md)
- [Custom Strategies Guide](../guides/custom_strategies.md)
- [Experiment Benchmarks](../../experiments/README.md)
