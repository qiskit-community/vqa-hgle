# HGLE Tutorials

This directory contains tutorials for using qiskit-addon-hgle.

## Tutorials

| Tutorial | Description |
|----------|-------------|
| [Getting Started](getting_started.md) | Basic introduction to HGLE |
| [Trust-Region Optimization](trust_region.md) | Using HGLE with trust-region optimizers (HGLETrustRegion, DFOTrustRegion, QFITrustRegion) |

## Prerequisites

```bash
pip install qiskit-addon-hgle
```

For larger systems (AerSampler):
```bash
pip install qiskit-aer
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

- [Architecture Documentation](../architecture/README.md) - Detailed module-by-module code documentation
- [Development workflow](../guides/development_workflow.md) - Task-oriented contributor guide
- [examples/](https://github.com/qiskit-community/qiskit-addon-hgle/tree/main/examples) - Runnable example scripts (MaxCut, MIS, LABS, QFITrustRegion, and more)
- [README.md](https://github.com/qiskit-community/qiskit-addon-hgle/blob/main/README.md) - Project overview, installation, and quick start
