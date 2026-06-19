# Creating Custom Strategies

This guide explains how to create custom strategies for the HGLE optimization pipeline. The strategy system uses a registry pattern that makes adding new strategies straightforward.

## Overview

HGLE supports composable strategies that can be combined to optimize different aspects of the evaluation pipeline:

| Strategy Type | Purpose | Lifecycle Hook |
|--------------|---------|----------------|
| Parameter transformation | Modify parameters before circuit execution | `on_prepare` |
| Evaluation screening | Skip unnecessary quantum evaluations | `should_skip_evaluation` |
| Sample processing | Merge or reweight samples | `on_samples_collected` |
| Weight computation | Compute importance weights | `compute_weights` |
| History tracking | Update internal state after evaluation | `on_evaluation_complete` |

## Quick Start

Adding a new strategy requires only **2-3 files**:

### Step 1: Define the Configuration

Create a dataclass in `qiskit_addon_hgle/strategies/configs.py`:

```python
@dataclass
class MyStrategyConfig:
    """Configuration for my custom strategy.
    
    Attributes:
        param1: Description of parameter 1.
        param2: Description of parameter 2.
    """
    param1: float = 1.0
    param2: int = 10
```

### Step 2: Create the Handler

Create a new file `qiskit_addon_hgle/strategies/_my_strategy.py`:

```python
"""My custom strategy handler."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ._base_handler import EvaluationContext, StrategyHandler
from ._registry import register_handler
from .configs import MyStrategyConfig


@register_handler(MyStrategyConfig)
class _MyStrategyHandler(StrategyHandler[MyStrategyConfig]):
    """Handler for my custom strategy.
    
    Describe what your strategy does and when to use it.
    """
    
    def __init__(self, config: MyStrategyConfig) -> None:
        super().__init__(config)
        # Initialize any internal state
        self._history: list[float] = []
    
    def on_prepare(self, ctx: EvaluationContext) -> EvaluationContext:
        """Called before circuit execution.
        
        Use this to transform parameters.
        """
        # Example: scale parameters
        ctx.transformed_params = ctx.params * self.config.param1
        ctx.extra["my_strategy_active"] = True
        return ctx
    
    def on_evaluation_complete(
        self, ctx: EvaluationContext, energy: float
    ) -> None:
        """Called after compression with final energy.
        
        Use this to update internal state.
        """
        self._history.append(energy)
    
    def clear(self) -> None:
        """Reset handler state."""
        self._history = []
```

### Step 3: Add Config Field to HGLEConfig

In `qiskit_addon_hgle/sampler.py`, add a field to `HGLEConfig`:

```python
@dataclass
class HGLEConfig:
    # ... existing fields ...
    
    # Add your strategy config field
    my_strategy: MyStrategyConfig | None = None
```

### Step 4: Export the Config (Optional)

For public API access, add exports in:

**`qiskit_addon_hgle/strategies/__init__.py`:**
```python
from .configs import (
    # ... existing exports ...
    MyStrategyConfig,
)
```

**`qiskit_addon_hgle/__init__.py`:**
```python
from .strategies import (
    # ... existing exports ...
    MyStrategyConfig,
)

__all__ = [
    # ... existing exports ...
    "MyStrategyConfig",
]
```

That's it! The registry automatically discovers your handler when the config is provided.

## Lifecycle Hooks Reference

### `on_prepare(ctx: EvaluationContext) -> EvaluationContext`

Called before circuit execution. Use for parameter transformations.

```python
def on_prepare(self, ctx: EvaluationContext) -> EvaluationContext:
    # Transform parameters (e.g., fix certain values)
    ctx.transformed_params = self._transform(ctx.params)
    
    # Store metadata in extra dict
    ctx.extra["transformation_applied"] = True
    
    return ctx
```

**Example use cases:**
- Layer collapse: Fix early QAOA layers to universal values
- Parameter scaling or normalization
- Adding noise for exploration

### `should_skip_evaluation(ctx: EvaluationContext) -> bool`

Decide whether to skip quantum evaluation entirely.

```python
def should_skip_evaluation(self, ctx: EvaluationContext) -> bool:
    # Skip if we've seen similar parameters before
    if self._is_similar_to_cached(ctx.transformed_params):
        return True
    return False
```

**Example use cases:**
- Surrogate model screening
- Caching previously evaluated points
- Early stopping criteria

### `get_skip_result(ctx: EvaluationContext) -> float | None`

Provide predicted energy when skipping evaluation.

```python
def get_skip_result(self, ctx: EvaluationContext) -> float | None:
    # Return predicted energy from surrogate model
    return self._surrogate.predict(ctx.transformed_params)
```

### `on_samples_collected(ctx: EvaluationContext) -> EvaluationContext`

Called after circuit execution with fresh samples. Use to process or augment samples.

```python
def on_samples_collected(self, ctx: EvaluationContext) -> EvaluationContext:
    # Merge with cached samples
    if self._cache is not None:
        merged_features, merged_energies, merged_weights = self._merge(
            ctx.features, ctx.energies, ctx.counts
        )
        ctx.features = merged_features
        ctx.energies = merged_energies
        ctx.weights = merged_weights
    
    return ctx
```

**Example use cases:**
- Warmstart: Merge fresh samples with cached samples
- Sample filtering or deduplication
- Data augmentation

### `compute_weights(ctx: EvaluationContext) -> NDArray[np.float64] | None`

Compute importance weights for samples. Return `None` to use default uniform weights.

```python
def compute_weights(self, ctx: EvaluationContext) -> NDArray[np.float64] | None:
    # Weight samples by energy deviation
    energies = ctx.energies
    mean_e = np.mean(energies)
    weights = np.abs(energies - mean_e)
    weights = weights / np.sum(weights)
    return weights
```

**Example use cases:**
- Adaptive shots: Weight by importance
- Outlier downweighting
- Leverage score weighting

### `on_evaluation_complete(ctx: EvaluationContext, energy: float) -> None`

Called after compression with the final energy. Use to update internal state.

```python
def on_evaluation_complete(
    self, ctx: EvaluationContext, energy: float
) -> None:
    # Track best energy
    if energy < self._best_energy:
        self._best_energy = energy
        self._best_params = ctx.transformed_params.copy()
    
    # Add observation to surrogate model
    self._observations.append((ctx.transformed_params, energy))
```

**Example use cases:**
- Warmstart: Cache samples for next iteration
- Surrogate: Add observation to training set
- Tracking optimization history

### `clear() -> None`

Reset handler state. Called when `HGLESampler.reset()` is invoked.

```python
def clear(self) -> None:
    self._cache = None
    self._best_energy = float("inf")
    self._observations = []
```

## EvaluationContext Reference

The `EvaluationContext` dataclass carries state through the pipeline:

```python
@dataclass
class EvaluationContext:
    params: NDArray[np.float64]           # Original parameters
    transformed_params: NDArray[np.float64]  # After transformation
    iteration: int                         # Current iteration number
    prev_params: NDArray[np.float64] | None  # Previous iteration params
    tau: float                             # Boltzmann temperature
    features: NDArray[np.float64] | None   # Feature matrix (after circuit)
    energies: NDArray[np.float64] | None   # Energy values (after circuit)
    counts: NDArray[np.int64] | None       # Sample counts (after circuit)
    weights: NDArray[np.float64] | None    # Sample weights
    extra: dict[str, Any]                  # Arbitrary metadata
```

Use `ctx.extra` to pass data between hooks or to downstream code.

## Complete Example: Momentum Strategy

Here's a complete example of a strategy that adds momentum to parameter updates:

**`qiskit_addon_hgle/strategies/configs.py`:**
```python
@dataclass
class MomentumConfig:
    """Configuration for momentum-based parameter smoothing.
    
    Attributes:
        momentum: Momentum coefficient (0 to 1).
        warmup_iterations: Iterations before momentum kicks in.
    """
    momentum: float = 0.9
    warmup_iterations: int = 5
```

**`qiskit_addon_hgle/strategies/_momentum.py`:**
```python
"""Momentum strategy for parameter smoothing."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ._base_handler import EvaluationContext, StrategyHandler
from ._registry import register_handler
from .configs import MomentumConfig


@register_handler(MomentumConfig)
class _MomentumHandler(StrategyHandler[MomentumConfig]):
    """Handler that applies momentum to parameter updates.
    
    Smooths parameter trajectories by blending current parameters
    with an exponential moving average of past parameters.
    """
    
    def __init__(self, config: MomentumConfig) -> None:
        super().__init__(config)
        self._ema_params: NDArray[np.float64] | None = None
        self._iteration = 0
    
    def on_prepare(self, ctx: EvaluationContext) -> EvaluationContext:
        self._iteration += 1
        
        # Skip momentum during warmup
        if self._iteration <= self.config.warmup_iterations:
            self._ema_params = ctx.params.copy()
            return ctx
        
        # Apply momentum: blend current with EMA
        if self._ema_params is not None:
            alpha = self.config.momentum
            smoothed = alpha * self._ema_params + (1 - alpha) * ctx.params
            ctx.transformed_params = smoothed
            ctx.extra["momentum_applied"] = True
        
        return ctx
    
    def on_evaluation_complete(
        self, ctx: EvaluationContext, energy: float
    ) -> None:
        # Update EMA with the parameters we actually evaluated
        if self._ema_params is None:
            self._ema_params = ctx.transformed_params.copy()
        else:
            alpha = self.config.momentum
            self._ema_params = alpha * self._ema_params + (1 - alpha) * ctx.transformed_params
    
    def clear(self) -> None:
        self._ema_params = None
        self._iteration = 0
```

**Usage:**
```python
from qiskit_addon_hgle import HGLEConfig, HGLESampler, MomentumConfig

config = HGLEConfig(
    n_samples=1024,
    momentum=MomentumConfig(momentum=0.9, warmup_iterations=5),
)

hgle = HGLESampler(sampler, ansatz, cost_op, config=config)
```

## Testing Your Strategy

Add tests in `tests/test_composable_strategies.py`:

```python
class TestMyStrategyHandler:
    """Tests for MyStrategy handler."""
    
    def test_handler_initialization(self):
        config = MyStrategyConfig(param1=2.0)
        handler = _MyStrategyHandler(config)
        assert handler.config.param1 == 2.0
    
    def test_on_prepare_transforms_params(self):
        config = MyStrategyConfig(param1=2.0)
        handler = _MyStrategyHandler(config)
        
        ctx = EvaluationContext(
            params=np.array([1.0, 2.0]),
            transformed_params=np.array([1.0, 2.0]),
            iteration=1,
            prev_params=None,
            tau=1.0,
        )
        
        result = handler.on_prepare(ctx)
        
        # Verify transformation
        np.testing.assert_array_equal(
            result.transformed_params,
            np.array([2.0, 4.0])  # scaled by param1=2.0
        )


class TestMyStrategyIntegration:
    """Integration tests for MyStrategy with HGLESampler."""
    
    def test_sampler_with_my_strategy(self):
        cost_op = _create_test_problem(3)
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()
        
        config = HGLEConfig(
            n_samples=100,
            my_strategy=MyStrategyConfig(),
        )
        
        hgle = HGLESampler(sampler, ansatz, cost_op, config=config)
        
        params = np.random.uniform(0, np.pi, 2)
        result = hgle.evaluate(params)
        
        assert result.energy is not None
```

## Best Practices

1. **Keep handlers stateless when possible** - Store only essential state that must persist across iterations.

2. **Use `ctx.extra` for metadata** - Don't add new fields to `EvaluationContext`; use the `extra` dict.

3. **Handle edge cases** - Check for `None` values in context fields, especially early in optimization.

4. **Document configuration** - Use docstrings to explain what each config parameter does.

5. **Test thoroughly** - Include both unit tests (handler methods) and integration tests (with HGLESampler).

6. **Consider composability** - Your strategy may run alongside others; don't assume exclusive access to context.

## Debugging Tips

To inspect what handlers are active:

```python
hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

# List active handlers
if hgle._pipeline:
    for handler in hgle._pipeline.handlers:
        print(f"Handler: {type(handler).__name__}")
        print(f"  Config: {handler.config}")
```

To trace lifecycle calls, add logging:

```python
import logging

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

class _MyStrategyHandler(StrategyHandler[MyStrategyConfig]):
    def on_prepare(self, ctx: EvaluationContext) -> EvaluationContext:
        logger.debug(f"on_prepare called with params: {ctx.params}")
        # ... rest of implementation
```
