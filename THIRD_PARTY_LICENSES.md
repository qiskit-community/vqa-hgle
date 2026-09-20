# Third-Party Licenses

This project is licensed under the Apache License, Version 2.0 (see
[`LICENSE.txt`](LICENSE.txt)). It also vendors a small amount of third-party
source code under different license terms, noted below.

## DFO trust-region optimizer (BSD-3-Clause)

**Files:**
- `qiskit_addon_hgle/optimizers/dfo/dfo_tr.py`
- `qiskit_addon_hgle/optimizers/dfo/quad_frob.py`
- `qiskit_addon_hgle/optimizers/dfo/trust_sub.py`

**License:** BSD-3-Clause
**Copyright:** (c) 2016, The Climate Corporation
**Original implementation:** Anahita Hassanzadeh (The Climate Corporation)

These modules implement a derivative-free trust-region optimizer based on
quadratic interpolation models, following:

> A.R. Conn, K. Scheinberg, and L.N. Vicente. *Introduction to
> Derivative-Free Optimization.* SIAM, 2009.

They are used in this project (via `qiskit_addon_hgle.optimizers.dfo` and
the `DFOTrustRegion` optimizer) with attribution preserved in each file's
module docstring.
