# Setup Guide

This guide explains how to install, build, and verify `scikit-learn` locally from source. You will learn the required compilers, quickstart install commands, test commands, and optional environment variables.

## Prerequisites

Build and dependency rules live in `pyproject.toml`, `meson.build`, and `sklearn/_min_dependencies.py`. OpenMP stands for Open Multi-Processing, a shared-memory multiprocessing standard.

| Category | Requirement | Source |
| :--- | :--- | :--- |
| Python | CPython `>=3.12` (supports 3.12 through 3.15) | `pyproject.toml`, `sklearn/meson.build` |
| C/C++ Compiler | GCC `>=8.0` (Linux), MSVC `>=19.20` (Windows), or Xcode CLT + `libomp` (macOS) | `meson.build`, `doc/developers/development_setup.rst` |
| Build Backend | `meson>=1.9.0`, `meson-python>=0.17.1`, `ninja`, `cython>=3.1.2,<3.2.6`, `numpy>=2`, `scipy>=1.12.0` | `pyproject.toml`, `meson.build` |
| Runtime Packages | `numpy>=1.26.3`, `scipy>=1.12.0`, `joblib>=1.4.0`, `narwhals>=2.0.1`, `threadpoolctl>=3.5.0` | `pyproject.toml`, `sklearn/_min_dependencies.py` |
| Test and Lint Tools | `pytest>=7.1.2`, `pytest-cov>=2.9.0`, `ruff==0.12.2`, `pyrefly>=1.2.0`, `cython-lint>=0.21.1`, `codespell>=2.4.1`, `sphinx-lint>=1.0.2` | `sklearn/_min_dependencies.py`, `build_tools/linting.sh` |

For containerized development, `.devcontainer/devcontainer.json` and `.devcontainer/setup.sh` configure an Ubuntu 24.04 environment with Micromamba.

## Quickstart Install and Run

Use `conda` (recommended) or `venv` with `pip>=23.1` to isolate dependencies.

### Option A: Conda Environment (macOS, Linux, Windows)

1. Clone the repository and enter its root folder:

```bash
git clone https://github.com/scikit-learn/scikit-learn.git
cd scikit-learn
```

2. Create the `sklearn-dev` environment with compilers and dependencies (macOS also needs `llvm-openmp`):

```bash
conda create -n sklearn-dev -c conda-forge python=3.12 \
  numpy scipy narwhals joblib threadpoolctl cython meson-python ninja \
  pytest pytest-cov ruff==0.12.2 pyrefly numpydoc compilers pre-commit
conda activate sklearn-dev
```

3. Build and install an editable package with verbose Meson rebuild output:

```bash
pip install --verbose --no-build-isolation --editable . --config-settings editable-verbose=true
```

### Option B: Python `venv` and `pip` (macOS and Linux)

1. Install system compilers first (`brew install libomp` on macOS, or `sudo apt-get install build-essential python3-dev` on Ubuntu).
2. Create and activate a virtual environment:

```bash
python3 -m venv sklearn-dev
source sklearn-dev/bin/activate
```

3. Install build, runtime, and test packages:

```bash
pip install wheel numpy scipy narwhals joblib threadpoolctl \
  cython meson-python ninja pytest pytest-cov ruff==0.12.2 pyrefly numpydoc pre-commit
```

4. Run `make dev` from the repository root (`Makefile`):

```bash
make dev
```

5. Optionally install git pre-commit hooks (`pre-commit install`).

`meson-python` automatically recompiles modified Cython extensions when you run `import sklearn`.

## Verify and Test

1. Print version and OpenMP status:

```bash
python -c "import sklearn; sklearn.show_versions()"
```

2. Confirm the printed `sklearn` version ends with `.dev0`.
3. Run a fast targeted test file:

```bash
pytest sklearn/tests/test_base.py
```

4. Run the full test suite (`pyproject.toml` sets `testpaths = "sklearn"`):

```bash
pytest
```

5. Run all repository linters and format checks:

```bash
./build_tools/linting.sh
```

6. Run `make clean` only when switching NumPy major versions (`Makefile`).

`pyproject.toml` and `.spin/cmds.py` also register `spin` shortcuts for testing, docs, and cleaning.

## Optional and Advanced Environment Variables

Set these variables before importing `sklearn` (`doc/developers/global_configuration.rst`).

### Essential Runtime and Build Variables

| Variable | Purpose | Default / Values | Source |
| :--- | :--- | :--- | :--- |
| `SKLEARN_ASSUME_FINITE` | Skips finiteness checks to speed up validation. | Unset (`False`) | `sklearn/_config.py` |
| `SKLEARN_WORKING_MEMORY` | Sets temporary array chunk limit in MiB. | `1024` | `sklearn/_config.py` |
| `SKLEARN_PAIRWISE_DIST_CHUNK_SIZE` | Sets row chunk size for pairwise distance kernels. | `256` | `sklearn/_config.py` |
| `SCIPY_ARRAY_API` | Enables SciPy Array API support when `array_api_dispatch=True`. | Set `"1"` to enable | `sklearn/utils/_array_api.py` |
| `SKLEARN_ENABLE_DEBUG_CYTHON_DIRECTIVES` | Enables Cython `boundscheck=True` at compile time. | `"0"` (disabled) | `sklearn/meson.build` |
| `SKLEARN_OMP_WAIT_POLICY` | Experimental hint (`"active"` or `"passive"`) for idle OpenMP threads. | Auto-probed | `sklearn/utils/_openmp_helpers.pyx` |

Note that `sklearn/__init__.py` sets `KMP_DUPLICATE_LIB_OK="True"` and `KMP_INIT_AT_FORK="FALSE"` at import time.

### Advanced Testing and CI Variables

Continuous Integration (CI) runs use these variables to control random number generator (RNG) seeds and test coverage.

| Variable | Purpose | Default / Values | Source |
| :--- | :--- | :--- | :--- |
| `SKLEARN_TESTS_GLOBAL_RANDOM_SEED` | Seeds tests using the `global_random_seed` fixture. | `42` (`0`–`99`, `"40-42"`, `"all"`) | `sklearn/conftest.py` |
| `SKLEARN_SEED` | Sets legacy NumPy and Python RNG seeds in `setup_module`. | Random int32 | `sklearn/__init__.py` |
| `SKLEARN_SKIP_NETWORK_TESTS` | Controls tests that fetch remote datasets. | `"1"` (`"0"` enables) | `sklearn/conftest.py` |
| `SKLEARN_RUN_FLOAT32_TESTS` | Enables `float32` runs in `global_dtype` fixtures. | `"0"` (`"1"` enables) | `sklearn/conftest.py` |
| `SKLEARN_WARNINGS_AS_ERRORS` | Turns Python warnings into test errors. | `"0"` (`"1"` enables) | `sklearn/conftest.py` |
| `SKLEARN_TESTS_USE_THREADING_BACKEND_WITH_HIGH_PARALLELISM` | Forces `joblib` threading backend with high thread counts. | Unset (`"1"` enables) | `sklearn/conftest.py` |
| `SKLEARN_SKIP_OPENMP_TEST` | Skips the OpenMP build check in `test_build.py`. | Unset | `sklearn/tests/test_build.py` |
| `SKLEARN_TEST_NO_OPENMP` | Marks macOS CI builds that intentionally disable OpenMP. | Unset | `doc/developers/global_configuration.rst` |
