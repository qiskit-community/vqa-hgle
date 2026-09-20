# This code is a Qiskit project.
#
# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Sphinx documentation builder configuration for qiskit-addon-hgle."""

from __future__ import annotations

import qiskit_sphinx_theme

project = "qiskit-addon-hgle"
copyright = "2025, IBM Research"  # pylint: disable=redefined-builtin
author = "IBM Research"

_version = "0.1.0"
release = _version
version = _version

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.doctest",
    "sphinx_copybutton",
    "myst_parser",
    "qiskit_sphinx_theme",
]

html_theme = "qiskit-ecosystem"

templates_path = ["_templates"]
html_static_path = ["_static"]
exclude_patterns = [
    "_build",
    "**.ipynb_checkpoints",
    # Directory-listing hub that duplicates the Tutorials toctree caption;
    # its two child pages are linked directly from the sidebar.
    "tutorials/README.md",
]

# -- MyST (Markdown) ---------------------------------------------------------
# The architecture / guides / tutorials pages are authored as Markdown; MyST
# renders them in-site rather than linking out to GitHub.
source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}
myst_enable_extensions = [
    "dollarmath",  # $...$ / $$...$$ math, used throughout the architecture notes
    "colon_fence",  # ::: fenced admonitions
    "deflist",
]
myst_heading_anchors = 3
# Markdown docs cross-link each other with relative .md paths (they double as
# GitHub-readable pages); let MyST resolve those to the built HTML pages.


# -- Napoleon (Google-style docstrings) -------------------------------------
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_use_param = True
napoleon_use_rtype = True

# -- Autodoc / autosummary ---------------------------------------------------
autosummary_generate = True
autoclass_content = "both"
autodoc_typehints = "description"
autodoc_default_options = {
    "members": True,
    "inherited-members": False,
    "show-inheritance": True,
}

# -- Intersphinx --------------------------------------------------------------
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "qiskit": ("https://quantum.cloud.ibm.com/docs/api/qiskit/", None),
}
