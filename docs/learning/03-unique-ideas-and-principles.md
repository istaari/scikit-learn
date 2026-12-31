# Unique Ideas and Principles

This document explains why `scikit-learn` adopts its non-obvious architectural choices and what trade-offs they impose. Each section links back to [02-technical-concepts.md](02-technical-concepts.md) for implementation mechanics.

## Design Choices Overview

| Design Choice | Problem Solved | Trade-Off or Constraint |
| :--- | :--- | :--- |
| Pure Constructors | Makes `clone()` and grid search predictable. | Invalid hyperparameters fail at `fit()`, not `__init__()`. |
| Nested Validation Skipping | Avoids redundant parameter checks in inner loops. | Meta-estimators must opt out with `False`. |
| Descriptors & `__init_subclass__` | Eliminates wrapper boilerplate across hundreds of estimators. | Harder static analysis; needs `BaseEstimator.__dir__`. |
| Opt-In Metadata Routing | Prevents silent parameter leaks without breaking legacy code. | Meta-estimators must implement `get_metadata_routing()`. |
| Lazy Container & Array API Support | Supports pandas, polars, Torch, and CuPy with zero hard deps. | Requires adapter protocols and opt-in env flags. |
| Tempita + Shared `_cyutility` | Specializes C/C++ kernels while shrinking wheel size. | Adds build-time codegen dependencies in Meson. |
| Contract Suite & Seed Sweeps | Enforces ecosystem invariants and catches seed-fragile tests. | New estimators must pass strict edge-case checks. |

## 1. Pure Constructors and Structural Cloning

See [Estimator Contract and Cloning](02-technical-concepts.md#estimator-contract-and-cloning) for how `BaseEstimator` inspects `__init__`.

Hyperparameter search calls `clone()` thousands of times, so `__init__` must remain cheap and side-effect-free. `_clone_parametrized()` enforces `param1 is not param2` (`sklearn/base.py`). It raises `RuntimeError` if `__init__` mutates arguments.

The trade-off is that invalid hyperparameters fail at `fit()`, and subclasses cannot use `__slots__`.

```python
# DO: bind arguments verbatim in __init__
def __init__(self, *, alpha=1.0):
    self.alpha = alpha

# DON'T: validate, copy, or compute in __init__
def __init__(self, *, alpha=1.0):
    self.alpha = float(alpha)  # Breaks clone() identity check!
```

## 2. Nested Validation Skipping

See [Two-Tier Validation](02-technical-concepts.md#two-tier-validation) for how `@_fit_context` validates `_parameter_constraints`.

Validating parameters on every internal call inside an ensemble or cross-validation (CV) loop wastes time. Setting `prefer_skip_nested_validation=True` disables inner `_validate_params()` calls while outer user calls still validate.

Meta-estimators like `Pipeline` and `BaseSearchCV` must pass `False` because they wrap unvalidated user sub-estimators.

```python
# DO: skip nested checks on leaf estimators, keep them on meta-estimators
@_fit_context(prefer_skip_nested_validation=True)   # Leaf: StandardScaler, Ridge
def fit(self, X, y): ...

@_fit_context(prefer_skip_nested_validation=False)  # Meta: Pipeline, BaseSearchCV
def fit(self, X, y): ...
```

## 3. Zero-Boilerplate Descriptors and Class Hooks

See [Composition](02-technical-concepts.md#composition-and-conditional-methods) and [Config and Output](02-technical-concepts.md#global-config-and-output-containers) for the underlying hooks.

Writing `set_output` wrappers and `set_<method>_request` methods on every estimator would create massive duplication. Instead, `_SetOutputMixin.__init_subclass__` wraps `transform` automatically. `_MetadataRequester` also attaches `RequestMethod` descriptors.

Similarly, `@available_if` hides invalid methods on meta-estimators at runtime (`hasattr(pipe, "predict_proba")`). The trade-off is indirection for static type checkers, mitigated by `BaseEstimator.__dir__()`.

## 4. Opt-In Metadata Routing and `transform_input`

See [Metadata Routing](02-technical-concepts.md#metadata-routing) for `MetadataRouter` and `process_routing()`.

Legacy `Pipeline.fit()` uses `step__param` prefixes, which cannot route metadata to `transform` or custom scorers cleanly. Keeping `enable_metadata_routing=False` by default preserves backward compatibility while letting users opt in.

`get_metadata_routing()` rebuilds `MetadataRouter` fresh on every call rather than caching it, preventing stale routes after `set_params()`. `Pipeline.transform_input=("X_val",)` also transforms validation sets through prefix slices before fitting downstream steps (`sklearn/pipeline.py`).

## 5. Dependency-Light DataFrames and Array API Support

See [Config and Output](02-technical-concepts.md#global-config-and-output-containers) and [Array API Dispatch](02-technical-concepts.md#array-api-dispatch) for adapter details.

Adding pandas, polars, PyTorch, or CuPy to `pyproject.toml` would bloat every installation. Instead, `sklearn` inspects inputs with `narwhals.stable.v2` (`sklearn/utils/validation.py`) and module-presence checks.

Output adapters import `pandas` or `polars` lazily only when `transform_output` requests them. The trade-off is maintaining adapter protocols and requiring `SCIPY_ARRAY_API=1` for Array API dispatch.

## 6. Code-Generated Cython, Shared `_cyutility`, and Thread-Safe Parallelism

See [Parallelism and Native Compute](02-technical-concepts.md#parallelism-and-native-compute) for the Meson and `Parallel` setup.

Writing separate Cython loops for `float32`, `float64`, dense, and sparse inputs causes heavy code duplication. `tempita.py` generates those specializations from `.tp` templates at build time (`sklearn/_loss/meson.build`).

With Cython `>=3.1.0`, `sklearn/meson.build` emits one shared `sklearn._cyutility` module. It also passes `-Xfreethreading_compatible=True` for free-threaded Python. At runtime, always pair `sklearn.utils.parallel.Parallel` with `sklearn.utils.parallel.delayed`:

```python
# DO: propagates thread-local get_config() and warning filters to workers
from sklearn.utils.parallel import Parallel, delayed

# DON'T: raw joblib.delayed drops active config_context() settings
from joblib import delayed
```

## 7. Executable Ecosystem Contracts and Seed Sweeps

See [Capability Tags and Contract Checks](02-technical-concepts.md#capability-tags-and-contract-checks) for `Tags` and `check_estimator()`.

Documented conventions alone drift over time, so `check_estimator()` turns `Tags` into executable tests. Any third-party estimator can run the same suite to verify cloning, pickling, and sparse support.

In Continuous Integration (CI), `SKLEARN_TESTS_GLOBAL_RANDOM_SEED` sweeps seeds 0 through 99 (`sklearn/conftest.py`). This catches seed-fragile assertions in nightly builds without slowing pull requests.
