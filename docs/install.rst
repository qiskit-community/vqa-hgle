============
Installation
============

qiskit-addon-hgle is published on PyPI.

.. code-block:: bash

   pip install qiskit-addon-hgle

Optional extras
================

.. list-table::
   :header-rows: 1

   * - Extra
     - Description
   * - ``aer``
     - Qiskit Aer simulator backend
   * - ``runtime``
     - IBM Quantum Runtime primitives
   * - ``gpu``
     - GPU-accelerated linear algebra
   * - ``qopt``
     - ``qopt-best-practices``-based transpilation passes
   * - ``surrogate``
     - Gaussian-process surrogate for the QFI trust-region optimizer

Install one or more extras with, e.g.:

.. code-block:: bash

   pip install "qiskit-addon-hgle[aer]"

From source
============

.. code-block:: bash

   git clone https://github.com/qiskit-community/qiskit-addon-hgle.git
   cd qiskit-addon-hgle
   pip install -e ".[dev]"
