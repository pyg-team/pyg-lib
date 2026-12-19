#!/bin/bash
set -ex

TORCH_VERSION="${1:?Specify torch version, e.g. 2.16.0}"
echo "TORCH_VERSION: ${TORCH_VERSION}"

# pyg-lib doesn't have torch as a dependency, so we need to explicitly install it when running tests.
if [[ "${TORCH_VERSION}" == "2.17.0" ]]; then
  export CIBW_BEFORE_BUILD="pip install ninja wheel setuptools && pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cpu"
  export CIBW_BEFORE_TEST="pip install pytest && pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cpu"
else
  export CIBW_BEFORE_BUILD="pip install ninja wheel setuptools && pip install torch==${TORCH_VERSION} --index-url https://download.pytorch.org/whl/cpu"
  export CIBW_BEFORE_TEST="pip install pytest && pip install torch==${TORCH_VERSION} --index-url https://download.pytorch.org/whl/cpu"
fi

# PyTorch 2.11 through 2.13 publish macOS wheels through CPython 3.14.
if [[ "${TORCH_VERSION}" == 2.1[123].* ]]; then
  export CIBW_TEST_SKIP="${CIBW_TEST_SKIP:-} cp315-*"
fi

# PyTorch 2.14's macOS arm64 cp315 wheel was built against CPython 3.15.0b3.
# CPython changed the PyThreadState layout in 3.15.0b4. Since then, calling
# backward() with this wheel corrupts the autograd worker's thread state
# and causes a segfault at shutdown, even without pyg-lib.
# See https://github.com/python/cpython/pull/151614
if [[ "${TORCH_VERSION}" == "2.14.0" ]]; then
  export CIBW_TEST_SKIP="${CIBW_TEST_SKIP:-} cp315-*"
fi

rm -rf Testing pyg_lib/libpyg.so build debug dist outputs  # for local testing
python -m cibuildwheel --output-dir dist
ls -ahl dist/
WHEELS=(dist/*.whl)
if [[ ${#WHEELS[@]} -ne 1 || ${WHEELS[0]} != *-cp311-abi3-* ]]; then
  echo "Expected exactly one cp311-abi3 wheel, found: ${WHEELS[*]}"
  exit 1
fi
delocate-listdeps -vv --all dist/*.whl

unzip dist/*.whl -d debug/
otool -L debug/pyg_lib/libpyg.so
otool -l debug/pyg_lib/libpyg.so
