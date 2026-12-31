# scikit-learn Developer Learning Guide

This guide helps you build a clear mental model of the `scikit-learn` codebase (`1.11.dev0`). You will learn how to build the project, trace execution, understand core abstractions, and evaluate design trade-offs.

## Project Summary

`scikit-learn` is a Python library for classical machine learning under the `BSD-3-Clause` license (`pyproject.toml`). It pairs a uniform Python estimator Application Programming Interface (API) with compiled Cython, C, and C++ extensions.

The build system compiles native kernels through `meson-python` and `cython` (`meson.build`). The existing Sphinx user and developer docs live in `doc/`, while `docs/learning/` holds this architectural guide.

## Reading Order

Follow these documents in order from local setup to design rationale.

| Step | Document | What You Will Learn |
| :--- | :--- | :--- |
| 00 | [00-setup.md](00-setup.md) | Prerequisites, copy-pasteable install commands, verification tests, and environment variables. |
| 01 | [01-architecture-and-flow.md](01-architecture-and-flow.md) | Top-level directory layout, system layers, components, and an end-to-end execution trace. |
| 02 | [02-technical-concepts.md](02-technical-concepts.md) | Core protocols, mixins, tags, two-tier validation, metadata routing, and compute dispatch. |
| 03 | [03-unique-ideas-and-principles.md](03-unique-ideas-and-principles.md) | Design rationale, architectural trade-offs, and contributor do-and-don't patterns. |

## Diagram Index

Each diagram uses standalone Scalable Vector Graphics (SVG) stored in `docs/learning/diagrams/`.

| Diagram | Topic | Referenced In |
| :--- | :--- | :--- |
| [architecture.svg](diagrams/architecture.svg) | Four-layer architecture from orchestration down to native compute. | [01-architecture-and-flow.md](01-architecture-and-flow.md) |
| [end-to-end-flow.svg](diagrams/end-to-end-flow.svg) | Cross-validation fit and prediction trace for `GridSearchCV` wrapping a `Pipeline`. | [01-architecture-and-flow.md](01-architecture-and-flow.md) |
| [concept-map.svg](diagrams/concept-map.svg) | Relationships around the `BaseEstimator` hub. | [02-technical-concepts.md](02-technical-concepts.md) |

## Coverage and Gaps

This guide focuses on the architectural spine rather than every algorithm module.

| Coverage Tier | Inspected Files and Directories |
| :--- | :--- |
| Inspected in depth | `pyproject.toml`, `meson.build`, `sklearn/meson.build`, `Makefile`, `sklearn/__init__.py`, `sklearn/_config.py`, `sklearn/_min_dependencies.py`, `sklearn/base.py`, `sklearn/pipeline.py`, `sklearn/model_selection/_search.py`, `sklearn/model_selection/_validation.py`, `sklearn/callback/`, `sklearn/frozen/`, `doc/developers/`, `build_tools/linting.sh`, `.spin/cmds.py`, `.devcontainer/` |
| Inspected in depth (`sklearn/utils/`) | `validation.py`, `_param_validation.py`, `_tags.py`, `_metadata_requests.py`, `_set_output.py`, `_array_api.py`, `_available_if.py`, `_dataframe.py`, `metaestimators.py`, `parallel.py`, `estimator_checks.py` |
| Sampled (representative) | `sklearn/preprocessing/_data.py`, `sklearn/linear_model/_ridge.py`, `sklearn/linear_model/_base.py`, `sklearn/compose/_column_transformer.py`, `sklearn/metrics/_scorer.py`, `sklearn/_loss/meson.build`, `sklearn/metrics/_pairwise_distances_reduction/meson.build` |
| Skipped | Remaining algorithm submodules (`tree/`, `ensemble/`, `svm/`, `cluster/`, `neighbors/`, `neural_network/`), `examples/`, `benchmarks/`, `asv_benchmarks/`, and Sphinx user-guide `.rst` files in `doc/modules/` |
