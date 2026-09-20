# Developer guide

Development of the `qiskit-addon-hgle` package takes place [on GitHub](https://github.com/qiskit-community/qiskit-addon-hgle).
The [Contributing to Qiskit](https://github.com/Qiskit/qiskit/blob/main/CONTRIBUTING.md) guide may serve as a
useful starting point, as this package builds on [Qiskit].

This package is written in [Python] and uses [tox] as a testing framework. The available `tox`
test environments (`py310`, `lint`, `type`, `docs`) are defined in [`tox.ini`](tox.ini). Tests live under
[`tests/`](tests/) and are run with [pytest].

Project configuration, including information about dependencies, is stored in [`pyproject.toml`](pyproject.toml).

We use [Sphinx] for documentation and [reno] for release notes.
We use [Google style docstrings](https://sphinxcontrib-napoleon.readthedocs.io/en/latest/example_google.html),
except we omit the type of each argument, as type information is redundant with Python
[type hints](https://docs.python.org/3/library/typing.html).

When adding a user-facing change, add a release note fragment with:

```bash
reno new <short-slug>
```

[Qiskit]: https://www.ibm.com/quantum/qiskit
[Python]: https://www.python.org/
[tox]: https://github.com/tox-dev/tox
[pytest]: https://docs.pytest.org/
[Sphinx]: https://www.sphinx-doc.org/
[reno]: https://docs.openstack.org/reno/
