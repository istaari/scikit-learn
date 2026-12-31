# Architecture and End-to-End Flow

This document maps the top-level layout, architectural layers, and main components of `scikit-learn`. You will also trace a complete `GridSearchCV` and `Pipeline` execution end to end.

## High-Level System Overview

`scikit-learn` organizes classical machine learning algorithms behind one uniform estimator Application Programming Interface (API). Every estimator exposes `fit` plus task methods such as `predict` or `transform`.

Importing `sklearn` loads `sklearn/__init__.py` quickly because `__getattr__` lazy-loads submodules on demand. Cross-cutting services handle validation, metadata routing, and parallelism below the public estimators.

Compiled Cython extensions and Basic Linear Algebra Subprograms (BLAS) or Linear Algebra Package (LAPACK) kernels execute compute-heavy loops. See [02-technical-concepts.md](02-technical-concepts.md) for how each mechanism works internally.

## Top-Level Directory Tree

```text
scikit-learn/
├── pyproject.toml              # Package metadata, runtime deps, pytest/ruff/spin config
├── meson.build                 # Root C/C++/Cython build config
├── Makefile                    # Convenience `dev` and `clean` targets
├── sklearn/                    # Core Python package, Cython kernels, and tests
│   ├── __init__.py             # Lazy submodule loader and OpenMP env defaults
│   ├── base.py                 # BaseEstimator, clone(), role mixins, @_fit_context
│   ├── _config.py              # Thread-local get_config / set_config / config_context
│   ├── pipeline.py             # Pipeline, FeatureUnion, make_pipeline
│   ├── compose/                # ColumnTransformer for heterogeneous columns
│   ├── model_selection/        # Cross-validation (CV) splitters, GridSearchCV
│   ├── metrics/                # Scorers and pairwise distance reductions
│   ├── callback/               # FitCallback lifecycle hooks and CallbackContext
│   ├── frozen/                 # FrozenEstimator wrapper
│   ├── utils/                  # Validation, tags, metadata routing, parallel, checks
│   ├── _loss/                  # Shared Cython loss functions (Tempita .tp)
│   ├── preprocessing/, linear_model/, tree/, ensemble/, svm/, ... # 35+ algorithm pkgs
│   └── tests/ & */tests/       # Co-located pytest suites (testpaths = "sklearn")
├── build_tools/                # CI scripts and linting.sh
├── maint_tools/                # Maintainer release and environment scripts
├── .spin/ & .devcontainer/     # Spin CLI commands and devcontainer config
├── doc/ & docs/learning/       # Sphinx docs (doc/) and this learning guide
└── examples/, benchmarks/, asv_benchmarks/
```

## Architecture Diagram and Component Breakdown

![scikit-learn Layered System Architecture](diagrams/architecture.svg)

| Component | Responsibility | Key Files |
| :--- | :--- | :--- |
| Package Entry & Config | Lazy-loads submodules and stores thread-local runtime flags. | `sklearn/__init__.py`, `sklearn/_config.py` |
| Core Estimator Contract | Defines parameter introspection, structural cloning, and role mixins. | `sklearn/base.py` |
| Composition & Frozen | Chains steps, slices columns, and freezes fitted estimators. | `sklearn/pipeline.py`, `sklearn/compose/_column_transformer.py`, `sklearn/frozen/_frozen.py` |
| Model Selection & Scorers | Runs CV splits, hyperparameter search, scoring, and refitting. | `sklearn/model_selection/_search.py`, `sklearn/model_selection/_validation.py`, `sklearn/metrics/_scorer.py` |
| Validation & Routing | Validates hyperparameters, inputs (`narwhals`), and metadata flow. | `sklearn/utils/_param_validation.py`, `sklearn/utils/validation.py`, `sklearn/utils/_metadata_requests.py` |
| Output & Callbacks | Wraps outputs as DataFrames and dispatches fit hooks. | `sklearn/utils/_set_output.py`, `sklearn/callback/_callback_support.py` |
| Parallel & Native Compute | Propagates worker config, limits BLAS threads, builds Cython/OpenMP kernels. | `sklearn/utils/parallel.py`, `meson.build`, `sklearn/meson.build`, `sklearn/utils/_array_api.py` |
| Contract Tests | Enforces estimator invariants across all built-in and custom classes. | `sklearn/utils/estimator_checks.py` |

## Primary End-to-End Execution Flow

The trace below follows this standard supervised workflow:

```python
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge())])
search = GridSearchCV(pipe, param_grid={"ridge__alpha": [0.1, 1.0, 10.0]}, cv=5)
search.fit(X, y)
y_pred = search.predict(X_new)
```

![End-to-End Execution Flow](diagrams/end-to-end-flow.svg)

### Step-by-Step Execution Trace

1. `BaseSearchCV.fit()` enters `@_fit_context` and validates search hyperparameters (`sklearn/model_selection/_search.py`).
2. `BaseSearchCV.fit()` resolves scorers, initializes `check_cv()`, and routes metadata.
3. `GridSearchCV._run_search()` expands `ParameterGrid` candidates and calls `evaluate_candidates()`.
4. `Parallel` and `delayed` dispatch each candidate-fold pair to `_fit_and_score()`.
5. `_fit_and_score()` clones the `Pipeline`, updates hyperparameters, and slices folds via `_safe_split()`.
6. `Pipeline.fit()` validates steps, resolves step metadata, and executes `Pipeline._fit()` (`sklearn/pipeline.py`).
7. `Pipeline._fit()` calls `StandardScaler.fit_transform()` through the callback wrapper (`sklearn/preprocessing/_data.py`).
8. `StandardScaler._partial_fit()` validates the training array, computes `mean_` and `scale_`, and returns transformed data.
9. `Ridge.fit()` validates the transformed inputs, calls `_ridge_regression()`, and stores `coef_`.
10. `_fit_and_score()` evaluates `_score()` on held-out fold data and returns fold metrics.
11. `BaseSearchCV._format_results()` builds `cv_results_`, selects the best candidate, and refits `best_estimator_` on full data.
12. `GridSearchCV.predict()` checks fitted state, transforms inputs, and calls `LinearModel._decision_function()` (`sklearn/linear_model/_base.py`).
