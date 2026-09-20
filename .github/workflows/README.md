# Continuous integration workflows

| Workflow | Trigger | Purpose |
|----------|---------|---------|
| [`lint.yml`](lint.yml) | push to `main`, PRs | `ruff check` + `mypy` via `tox -e lint` |
| [`test_latest_versions.yml`](test_latest_versions.yml) | push to `main`, PRs | Test suite on Python 3.10–3.12 (Ubuntu) + 3.12 (macOS) |
| [`test_minimum_versions.yml`](test_minimum_versions.yml) | push to `main`, PRs | Test suite against the dependency floor (`constraints_min.txt`) |
| [`test_development_versions.yml`](test_development_versions.yml) | weekly schedule | Test suite against Qiskit `main` (early breakage warning) |
| [`coverage.yml`](coverage.yml) | push to `main`, PRs | Coverage report (`fail_under = 90` from `pyproject.toml`) |
| [`docs.yml`](docs.yml) | push to `main`, PRs | Build Sphinx docs via `tox -e docs` |
| [`release.yml`](release.yml) | version tags `v*` | Build sdist/wheel and publish to PyPI (Trusted Publishing) |

Dependency updates are managed by [`dependabot.yml`](../dependabot.yml).
