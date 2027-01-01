# VarTodd

This source-only branch contains the C++ TOHPE and TODD search library,
the pyvartodd Python extension, and native regression tests. All tests
generate their inputs in memory. The branch includes no datasets, Python
search scripts, or benchmark results.

## Build and test

Use CMake 3.20 or newer and a C++20 compiler. CMake fetches
`unordered_dense` and, for the default Python build, `pybind11`.
The Python extension requires Python development headers. Install NumPy
in your Python environment to exchange matrices in memory.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Use `-DBUILD_PYTHON_BINDINGS=OFF` for a C++-only build. Set
`-DVARTODD_ENABLE_NATIVE_ARCH=OFF` when building for another CPU.

## Python example

For a single-configuration build, run this from the project root.

```sh
PYTHONPATH=pyvartodd python - <<'PY'
import numpy as np
import pyvartodd as vt

words = 3 * np.arange(1, 41)
matrix = vt.Matrix.from_numpy((words[:, None] >> np.arange(7)) & 1)
result = vt.policy_iteration(matrix, vt.PolicyConfig(), 37)
print([state.to_numpy().shape for state in result.states])
PY
```

## Optional file I/O

The default build has no NumPy file dependency. To enable the C++ methods
`Matrix::from_npy` and `Matrix::save_npy`, set `-DVARTODD_ENABLE_NPY=ON`.
This fetches `cnpy++` and requires Boost (filesystem and iostreams), zlib,
and libzip. Setting `-DBUILD_DEMONSTRATION=ON` also enables these methods
and requires Boost.Program_options.

The demo accepts a user-supplied two-dimensional uint8 matrix. Run
`build/bin/vartodd_demo --help` for the available search options.
