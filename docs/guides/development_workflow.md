# Development Workflow Guide

This guide covers development workflows for contributing to `qiskit-addon-hgle`.

## Overview: Branches vs Forks

| Approach | Best For | Advantages |
|----------|----------|------------|
| **Branches** | Team members with write access | Simpler workflow, direct collaboration |
| **Forks** | External contributors, open-source contributions | No write access needed, isolated experimentation |

**Recommendation:** Use branches for internal team development. Use forks for external contributions or when you don't have write access to the main repository.

## Environment Setup

We use [uv](https://docs.astral.sh/uv/) for fast, reliable dependency management.

### Install uv

```bash
# macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Or with Homebrew
brew install uv
```

### Clone and Setup

```bash
# Clone the repository
git clone https://github.com/qiskit-community/qiskit-addon-hgle.git
cd qiskit-addon-hgle

# Install dependencies (creates .venv automatically)
uv sync

# Install with all optional dependencies
uv sync --all-extras

# Verify installation
uv run python -c "import qiskit_addon_hgle; print('OK')"
```

## Branch-Based Development (Team Members)

Use this workflow if you have write access to the repository.

### Branch Naming Conventions

| Prefix | Purpose | Example |
|--------|---------|---------|
| `feature/` | New features | `feature/adaptive-rank` |
| `fix/` | Bug fixes | `fix/warmstart-weights` |
| `experiment/` | Research experiments (may not merge) | `experiment/neural-surrogate` |
| `docs/` | Documentation updates | `docs/tutorial-update` |
| `refactor/` | Code refactoring | `refactor/strategy-pipeline` |

### Workflow Steps

#### 1. Start from latest main

```bash
git checkout main
git pull origin main
```

#### 2. Create feature branch

```bash
git checkout -b feature/my-feature
```

#### 3. Develop and test

```bash
# Make changes...

# Run tests
uv run pytest tests/ -v

# Run specific test file
uv run pytest tests/test_compression.py -v

# Run with coverage
uv run pytest tests/ --cov=qiskit_addon_hgle
```

#### 4. Commit changes

```bash
git add <files>
git commit -m "feat: add new compression strategy

Detailed description of changes.

Co-Authored-By: Your Name <email@example.com>"
```

#### 5. Push and merge

```bash
# Push branch to remote
git push -u origin feature/my-feature

# When ready, merge to main
git checkout main
git merge feature/my-feature
git push origin main

# Clean up
git branch -d feature/my-feature
git push origin --delete feature/my-feature
```

### Quick Reference

```bash
# Full workflow in one block
git checkout main && git pull
git checkout -b feature/my-feature

# ... make changes ...

uv run pytest tests/ -v
git add . && git commit -m "feat: description"
git push -u origin feature/my-feature

# After review/approval
git checkout main
git merge feature/my-feature
git push origin main
```

## Fork-Based Development (External Contributors)

Use this workflow if you don't have write access or prefer isolated development.

### When to Use Forks

- You're an external contributor without write access
- You want to maintain a long-lived divergent version
- You're experimenting and don't want to clutter the main repo
- Corporate policies require fork-based contributions

### Initial Setup

#### 1. Fork on GitHub

Click "Fork" on [https://github.com/qiskit-community/qiskit-addon-hgle](https://github.com/qiskit-community/qiskit-addon-hgle)

#### 2. Clone your fork

```bash
git clone https://github.com/YOUR_USERNAME/qiskit-addon-hgle.git
cd qiskit-addon-hgle
```

#### 3. Add upstream remote

```bash
git remote add upstream https://github.com/qiskit-community/qiskit-addon-hgle.git

# Verify remotes
git remote -v
# origin    https://github.com/YOUR_USERNAME/qiskit-addon-hgle.git (fetch)
# origin    https://github.com/YOUR_USERNAME/qiskit-addon-hgle.git (push)
# upstream  https://github.com/qiskit-community/qiskit-addon-hgle.git (fetch)
# upstream  https://github.com/qiskit-community/qiskit-addon-hgle.git (push)
```

#### 4. Install dependencies

```bash
uv sync --all-extras
```

### Development Workflow

#### 1. Sync fork with upstream

Always sync before starting new work:

```bash
git fetch upstream
git checkout main
git merge upstream/main
git push origin main
```

#### 2. Create feature branch

```bash
git checkout -b feature/my-feature
```

#### 3. Develop and test

```bash
# Make changes...

# Run tests
uv run pytest tests/ -v
```

#### 4. Commit and push to your fork

```bash
git add <files>
git commit -m "feat: description"
git push origin feature/my-feature
```

#### 5. Create Pull Request

1. Go to your fork on GitHub
2. Click "Compare & pull request"
3. Set base repository to `qiskit-community/qiskit-addon-hgle`
4. Set base branch to `main`
5. Fill in PR title and description
6. Click "Create pull request"

### Keeping Your Fork Updated

```bash
# Fetch upstream changes
git fetch upstream

# Update main branch
git checkout main
git merge upstream/main
git push origin main

# Rebase feature branch (if needed)
git checkout feature/my-feature
git rebase main
git push origin feature/my-feature --force-with-lease
```

### Quick Reference

```bash
# Sync fork and start new feature
git fetch upstream
git checkout main
git merge upstream/main
git push origin main
git checkout -b feature/my-feature

# ... make changes ...

uv run pytest tests/ -v
git add . && git commit -m "feat: description"
git push origin feature/my-feature

# Then create PR via GitHub UI
```

## Running Tests

```bash
# Run all tests
uv run pytest tests/ -v

# Run specific test file
uv run pytest tests/test_compression.py -v

# Run specific test class
uv run pytest tests/test_compression.py::TestCompression -v

# Run specific test method
uv run pytest tests/test_compression.py::TestCompression::test_basic -v

# Run with coverage report
uv run pytest tests/ --cov=qiskit_addon_hgle --cov-report=term-missing

# Run tests matching a pattern
uv run pytest tests/ -k "trust_region" -v

# Run tests in parallel (faster)
uv run pytest tests/ -n auto
```

## Code Style

### Formatting

We follow standard Python conventions:

- **Line length:** 88 characters (Black default)
- **Imports:** Sorted with `isort`
- **Type hints:** Required for public APIs

```bash
# Format code (if black/ruff is configured)
uv run black qiskit_addon_hgle/
uv run isort qiskit_addon_hgle/

# Check formatting without changes
uv run black --check qiskit_addon_hgle/
```

### Docstrings

Use Google-style docstrings:

```python
def compress(self, A: NDArray, energies: NDArray) -> CompressionResult:
    """Compress feature matrix and estimate energy.

    Args:
        A: Feature matrix of shape (n_samples, n_features).
        energies: Energy values for each sample.

    Returns:
        CompressionResult with energy estimate and diagnostics.

    Raises:
        ValueError: If A and energies have incompatible shapes.
    """
```

## Commit Message Guidelines

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>(<scope>): <description>

[optional body]

[optional footer]
```

### Types

| Type | Description |
|------|-------------|
| `feat` | New feature |
| `fix` | Bug fix |
| `docs` | Documentation only |
| `refactor` | Code change that neither fixes a bug nor adds a feature |
| `test` | Adding or updating tests |
| `chore` | Maintenance tasks |

### Examples

```bash
# Feature
git commit -m "feat(compression): add adaptive rank selection"

# Bug fix
git commit -m "fix(warmstart): correct weight normalization"

# Documentation
git commit -m "docs: add trust-region optimizer tutorial"

# With body
git commit -m "feat(optimizers): add QFI trust-region optimizer

Implements a per-axis exact sinusoid fit combined with the ansatz's
Quantum Fisher Information metric to define an ellipsoidal trust
region for native-gate variational ansatzes.

Closes #42"
```

## Pull Request Guidelines

### PR Title

Use the same format as commit messages:

```
feat(compression): add adaptive rank selection
```

### PR Description Template

```markdown
## Summary
Brief description of what this PR does.

## Changes
- Change 1
- Change 2

## Test Plan
- [ ] Unit tests added/updated
- [ ] Integration tests pass
- [ ] Manual testing completed

## Related Issues
Closes #123
```

### Before Submitting

1. **Tests pass:** `uv run pytest tests/ -v`
2. **No merge conflicts:** Rebase on latest main
3. **Documentation updated:** If adding new features
4. **Commit history clean:** Squash WIP commits if needed

## Getting Help

- **Questions:** Open a GitHub issue with the `question` label
- **Bugs:** Open a GitHub issue with the `bug` label
- **Feature requests:** Open a GitHub issue with the `enhancement` label
