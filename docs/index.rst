=================
qiskit-addon-hgle
=================

Overview
========

**Hamiltonian-Guided Leverage Embedding (HGLE)** is a compression technique that uses
leverage-score sampling to enable efficient energy landscape approximation in QAOA and
other variational quantum algorithms. This Qiskit addon provides a layered architecture
from pure functions to a complete ``MinimumEigensolver``-like interface, plus a family of
trust-region optimizers, including a Quantum-Fisher-Information-shaped trust region.

.. toctree::
   :hidden:

   Documentation home <self>
   Installation instructions <install>

.. toctree::
   :hidden:
   :caption: Tutorials

   Getting started <tutorials/getting_started>
   Trust-region optimization <tutorials/trust_region>

.. toctree::
   :hidden:
   :caption: Explanations

   Architecture overview <architecture/README>
   Development workflow <guides/development_workflow>

.. toctree::
   :hidden:
   :caption: Architecture reference
   :glob:

   architecture/*

.. toctree::
   :hidden:
   :caption: API reference

   apidocs/index
   Release notes <release-notes>
   GitHub <https://github.com/qiskit-community/qiskit-addon-hgle>
