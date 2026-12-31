# Technical Concepts and Concept Map

This document explains the core abstractions, protocols, and runtime mechanisms used across `scikit-learn`. You will learn how these building blocks connect around `BaseEstimator` using real repository patterns.

![scikit-learn Core Technical Concept Map](diagrams/concept-map.svg)

## Concept Summary

| Concept | Core Symbols | Primary Files | Role |
| :--- | :--- | :--- | :--- |
| Estimator Contract | `BaseEstimator`, `clone`, `get_params`, `set_params` | `sklearn/base.py` | Uniform constructor, parameter, serialization, and cloning contract. |
| Role Mixins | `ClassifierMixin`, `RegressorMixin`, `TransformerMixin`, `ClusterMixin` | `sklearn/base.py` | Default `score`, `fit_transform`, or `fit_predict` and tag defaults. |
| Capability Tags | `Tags`, `InputTags`, `TargetTags`, `get_tags` | `sklearn/utils/_tags.py` | Dataclass metadata describing estimator capabilities and input rules. |
| Contract Checks | `check_estimator`, `parametrize_with_checks` | `sklearn/utils/estimator_checks.py` | Automated test suite enforcing API compliance. |
| Two-Tier Validation | `_parameter_constraints`, `@_fit_context`, `validate_data`, `check_is_fitted` | `sklearn/utils/_param_validation.py`, `sklearn/utils/validation.py` | Separates hyperparameter checks from data and state checks. |
| Composition | `_BaseComposition`, `Pipeline`, `ColumnTransformer`, `@available_if` | `sklearn/utils/metaestimators.py`, `sklearn/pipeline.py`, `sklearn/utils/_available_if.py` | Builds nested estimators and exposes methods conditionally. |
| Metadata Routing | `_MetadataRequester`, `MetadataRequest`, `MetadataRouter`, `process_routing` | `sklearn/utils/_metadata_requests.py` | Routes `sample_weight`, `groups`, and custom metadata safely. |
| Config & Output | `get_config`, `set_config`, `config_context`, `_SetOutputMixin` | `sklearn/_config.py`, `sklearn/utils/_set_output.py` | Thread-local runtime flags and pandas/polars output wrapping. |
| Parallel & Native | `Parallel`, `delayed`, `_threadpool_controller_decorator`, `tempita.py` | `sklearn/utils/parallel.py`, `sklearn/meson.build`, `sklearn/_build_utils/tempita.py` | Worker config propagation, BLAS control, and Cython builds. |
| Array API Dispatch | `get_namespace`, `get_namespace_and_device` | `sklearn/utils/_array_api.py` | Dispatches array operations to NumPy, PyTorch, or CuPy. |
| Fit Callbacks | `CallbackSupportMixin`, `FitCallback`, `CallbackContext` | `sklearn/callback/_callback_support.py`, `sklearn/callback/_base.py` | Lifecycle hooks for monitoring during `fit`. |

## Estimator Contract and Cloning

Every estimator inherits from `BaseEstimator` (`sklearn/base.py`). Its `__init__` must bind every hyperparameter as an explicit argument, with no `*args` or `**kwargs`.

`BaseEstimator._get_param_names()` inspects `__init__` to power parameter inspection and updates. Nested estimators use double-underscore paths such as `ridge__alpha=1.0`.

`clone(estimator)` constructs a fresh unfitted copy with identical hyperparameters (`sklearn/base.py`). Custom estimators can override `__sklearn_clone__()`, which `FrozenEstimator` uses to return itself unchanged (`sklearn/frozen/_frozen.py`).

Learned state lives only in trailing-underscore fitted attributes such as `coef_` or `mean_`. During pickling, `__getstate__()` stamps `_sklearn_version` on the state dictionary. `__setstate__()` then emits `InconsistentVersionWarning` if versions differ.

## Role Mixins and Cooperative MRO

Task mixins supply default scoring and composite methods (`sklearn/base.py`):
- `ClassifierMixin` provides `score` using `accuracy_score`.
- `RegressorMixin` provides `score` using `r2_score`.
- `TransformerMixin` provides `fit_transform` and `set_output`.
- `ClusterMixin` provides `fit_predict`.

Feature-name mixins such as `OneToOneFeatureMixin` implement `get_feature_names_out()`.

In Python's Method Resolution Order (MRO), mixins must appear to the left of `BaseEstimator`. This lets `super().__sklearn_tags__()` chain cleanly down to `BaseEstimator.__sklearn_tags__()`:

```python
# From sklearn/preprocessing/_data.py
class StandardScaler(
    CallbackSupportMixin, OneToOneFeatureMixin, TransformerMixin, BaseEstimator
):
    ...
```

## Capability Tags and Contract Checks

`sklearn/utils/_tags.py` defines typed dataclasses for estimator, input, target, transformer, classifier, and regressor tags. Call `get_tags(estimator)` to inspect capabilities such as `input_tags.pairwise` or `array_api_support`.

Runtime helpers read these tags directly. For example, `_safe_split()` checks `input_tags.pairwise` to slice square kernel matrices on both axes (`sklearn/utils/metaestimators.py`).

`check_estimator()` and `parametrize_with_checks()` run standardized contract tests against any estimator (`sklearn/utils/estimator_checks.py`).

## Two-Tier Validation

`scikit-learn` separates hyperparameter validation from data validation:

```python
class MyEstimator(BaseEstimator):
    _parameter_constraints = {"alpha": [Interval(Real, 0, None, closed="left")]}

    @_fit_context(prefer_skip_nested_validation=True)
    def fit(self, X, y):
        X, y = validate_data(self, X, y, reset=True)
        self.is_fitted_ = True
        return self
```

1. **Tier 1 (Hyperparameters)**: `@_fit_context` validates constructor arguments against `_parameter_constraints` (`sklearn/utils/_param_validation.py`).
2. **Tier 2 (Data and State)**: `validate_data(reset=True)` checks arrays or `narwhals.stable.v2` DataFrames (`sklearn/utils/validation.py`).
3. **Tier 3 (Inference Guard)**: `predict` and `transform` call `check_is_fitted()` before transforming or predicting.

## Composition and Conditional Methods

Composite estimators such as `Pipeline` and `ColumnTransformer` inherit from `_BaseComposition`. `_BaseComposition` manages nested `(name, estimator)` tuples during parameter inspection and updates.

Because meta-estimators only expose methods like `predict` when their inner estimator does, they use `@available_if` (`sklearn/utils/_available_if.py`):

```python
# Pattern from sklearn/pipeline.py
@available_if(_final_estimator_has("predict"))
def predict(self, X, **params):
    check_is_fitted(self)
    ...
```

## Metadata Routing

Metadata routing (`sklearn/utils/_metadata_requests.py`, from scikit-learn Enhancement Proposal SLEP006) controls how `sample_weight` or `groups` flow through meta-estimators.

`BaseEstimator` inherits `_MetadataRequester`, which attaches `set_<method>_request()` descriptors dynamically. Leaf estimators return a `MetadataRequest`; meta-estimators build a `MetadataRouter` in `get_metadata_routing()`.

```python
with sklearn.config_context(enable_metadata_routing=True):
    ridge = Ridge().set_fit_request(sample_weight=True)
    pipe = Pipeline([("scaler", StandardScaler()), ("ridge", ridge)])
    pipe.fit(X, y, sample_weight=weights)
```

When `enable_metadata_routing=True`, `process_routing()` resolves aliases and rejects unrequested metadata.

## Global Config and Output Containers

`sklearn/_config.py` stores defaults in `_global_config`. It exposes thread-local access via `get_config()`, `set_config()`, and `config_context()`.

`_SetOutputMixin` uses `__init_subclass__` to wrap transformer methods automatically (`sklearn/utils/_set_output.py`). When configured, `PandasAdapter` or `PolarsAdapter` formats outputs using `get_feature_names_out()`:

```python
scaler = StandardScaler().set_output(transform="pandas")
df_scaled = scaler.fit_transform(df)
```

## Parallelism and Native Compute

`Parallel` and `delayed` wrap `joblib.Parallel`. They propagate thread-local `get_config()` settings and warning filters into workers (`sklearn/utils/parallel.py`).

To prevent Basic Linear Algebra Subprograms (BLAS) and Open Multi-Processing (OpenMP) oversubscription, `_threadpool_controller_decorator` limits BLAS threads via `threadpoolctl`. `sklearn/utils/_openmp_helpers.pyx` probes whether idle OpenMP threads spin or sleep.

Compiled extensions use `meson.build` and `sklearn/_build_utils/tempita.py` to generate Cython code from `.tp` templates.

## Array API Dispatch

When `array_api_dispatch=True` and `SCIPY_ARRAY_API=1`, estimators call `get_namespace_and_device()`. This helper uses vendored `array_api_compat` (`sklearn/utils/_array_api.py`) to run on NumPy, PyTorch, or CuPy arrays.

## Fit Callbacks

`CallbackSupportMixin` lets estimators register `FitCallback` instances (`sklearn/callback/_callback_support.py`). `@_fit_context` activates `callback_management_context`, and meta-estimators pass `CallbackContext` subcontexts to child estimators.
