#!/bin/bash
set -ex

CUDA_VERSION="${1:?Specify cuda version, e.g. cpu, cu130}"
TORCH_VERSION="${2:?Specify torch version, e.g. 2.16.0}"
ARCH="${3:-x86_64}"
case "${ARCH}" in
  x86_64 | aarch64)
    ;;
  arm64)
    ARCH=aarch64
    ;;
  *)
    echo "Unsupported architecture: ${ARCH}"
    exit 1
    ;;
esac

echo "CUDA_VERSION: ${CUDA_VERSION}"
echo "TORCH_VERSION: ${TORCH_VERSION}"
echo "ARCH: ${ARCH}"

source ./.github/workflows/cuda/Linux-env.sh "${CUDA_VERSION}"
echo "FORCE_CUDA: ${FORCE_CUDA}"
echo "TORCH_CUDA_ARCH_LIST: ${TORCH_CUDA_ARCH_LIST}"

export CIBW_ARCHS_LINUX="${ARCH}"
# pyg-lib doesn't have torch as a dependency, so we need to explicitly install it when running tests.
if [[ "${TORCH_VERSION}" == "2.17.0" ]]; then
  export CIBW_BEFORE_BUILD="pip install ninja wheel setuptools MarkupSafe && pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/${CUDA_VERSION}"
  export CIBW_BEFORE_TEST="pip install pytest MarkupSafe && pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/${CUDA_VERSION}"
else
  export CIBW_BEFORE_BUILD="pip install ninja wheel setuptools MarkupSafe && pip install torch==${TORCH_VERSION} --index-url https://download.pytorch.org/whl/${CUDA_VERSION}"
  export CIBW_BEFORE_TEST="pip install pytest MarkupSafe && pip install torch==${TORCH_VERSION} --index-url https://download.pytorch.org/whl/${CUDA_VERSION}"
fi

# PyTorch 2.11 and 2.12 publish wheels through CPython 3.14.
if [[ "${TORCH_VERSION}" == 2.1[12].* ]]; then
  export CIBW_TEST_SKIP="${CIBW_TEST_SKIP:-} cp315-*"
fi

if [[ "${CUDA_VERSION}" == "cu"* ]]; then
  # Use CUDA-pre-installed image
  MANYLINUX_VERSION=$(cat .github/workflows/docker/manylinux-version)
  export "CIBW_MANYLINUX_${ARCH^^}_IMAGE=ghcr.io/pyg-team/pyg-lib/manylinux_2_28_${ARCH}:${CUDA_VERSION}-${MANYLINUX_VERSION}"
else
  export "CIBW_MANYLINUX_${ARCH^^}_IMAGE=quay.io/pypa/manylinux_2_28_${ARCH}"
fi

rm -rf Testing pyg_lib/libpyg.so build debug dist outputs  # for local testing
python -m cibuildwheel --output-dir dist
ls -ahl dist/
WHEELS=(dist/*.whl)
if [[ ${#WHEELS[@]} -ne 1 || ${WHEELS[0]} != *-cp311-abi3-* ]]; then
  echo "Expected exactly one cp311-abi3 wheel, found: ${WHEELS[*]}"
  exit 1
fi
python -m auditwheel show dist/*.whl

unzip dist/*.whl -d debug/
ldd debug/pyg_lib/libpyg.so
readelf -d debug/pyg_lib/libpyg.so
