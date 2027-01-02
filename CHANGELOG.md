# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Restored support for PyTorch 2.11 ([#758](https://github.com/pyg-team/pyg-lib/pull/758))
- Added CUDA 13.5 wheels for PyTorch 2.16 on Linux and Windows
- Added PyTorch 2.16 support ([#754](https://github.com/pyg-team/pyg-lib/pull/754))
- Migrated `spmm`, `non_diag_mask`, `sample_adj`, `ego_k_hop_sample_adj`, `hgt_sample`, `relabel`, and `relabel_one_hop` from `torch-sparse`
- Added induced subgraphs for homogeneous and heterogeneous neighbor sampling
- Added biased random walks and optional edge indices on CPU and CUDA
- Added CPython 3.15 support using the existing stable ABI wheels
- Added support for integer means in CSR and COO segment reductions

### Changed

- Skip TorchScript-only tests when PyTorch does not provide `torch.jit.script`
- Skip macOS PyTorch 2.14 wheel tests on Python 3.15, where PyTorch crashes during interpreter shutdown ([#756](https://github.com/pyg-team/pyg-lib/pull/756))

### Deprecated

### Removed

### Fixed

- Fixed sampling bias in `hetero_neighbor_sample` when processing multiple edge types in parallel on CPU ([#749](https://github.com/pyg-team/pyg-lib/issues/749))
- Updated METIS to fix a buffer overflow during graph coarsening
- Fixed illegal instruction crashes in METIS on Linux CPUs without AVX-512 support
- Fixed segment gradients for source positions outside CSR pointer ranges and retained gather gradients for unsorted COO indices

### Security

## [0.10.0] - 2026-12-03

### Added

- Added CUDA 13.4 wheels for PyTorch 2.15 on Linux and Windows ([#743](https://github.com/pyg-team/pyg-lib/pull/743))
- Added PyTorch 2.15 support ([#738](https://github.com/pyg-team/pyg-lib/pull/738))

### Removed

- Dropped support for Python 3.10 ([#738](https://github.com/pyg-team/pyg-lib/pull/738))
- Dropped support for CUDA 12.x and pre-Turing GPU architectures ([#725](https://github.com/pyg-team/pyg-lib/pull/725))
- Dropped support for PyTorch 2.11

## [0.9.0] - 2026-09-04

### Added

- Added PyTorch 2.14 support ([#720](https://github.com/pyg-team/pyg-lib/pull/720))

### Removed

- Dropped support for PyTorch 2.10 ([#706](https://github.com/pyg-team/pyg-lib/pull/706))

## [0.8.0] - 2026-07-21

### Added

- Added PyTorch 2.13 support ([#697](https://github.com/pyg-team/pyg-lib/pull/697))
- Added Linux `aarch64` manylinux wheel and CUDA Docker image builds ([#683](https://github.com/pyg-team/pyg-lib/pull/683))

### Changed

- Built wheels against CPython's stable ABI so that one wheel supports Python
  3.10 through 3.14 for each platform/PyTorch/CUDA/architecture combination
  ([#700](https://github.com/pyg-team/pyg-lib/pull/700))

### Removed

- Dropped support for PyTorch 2.9 ([#681](https://github.com/pyg-team/pyg-lib/pull/681))

## [0.7.0] - 2026-06-05

### Added

- Added CUDA 13.2 support to `manylinux` Dockerfile ([#610](https://github.com/pyg-team/pyg-lib/pull/610))
- Add PyTorch 2.12 support ([#629](https://github.com/pyg-team/pyg-lib/pull/629), [#630](https://github.com/pyg-team/pyg-lib/pull/630), [#637](https://github.com/pyg-team/pyg-lib/pull/637), [#647](https://github.com/pyg-team/pyg-lib/pull/647))
- Migrated `rusty1s/pytorch_scatter` to `pyg-lib` ([#649](https://github.com/pyg-team/pyg-lib/pull/649), [#650](https://github.com/pyg-team/pyg-lib/pull/650), [#651](https://github.com/pyg-team/pyg-lib/pull/651), [#652](https://github.com/pyg-team/pyg-lib/pull/652), [#653](https://github.com/pyg-team/pyg-lib/pull/653), [#654](https://github.com/pyg-team/pyg-lib/pull/654), [#655](https://github.com/pyg-team/pyg-lib/pull/655))

### Changed

- Upgraded C++ standard from C++17 to C++20 required by PyTorch ([#639](https://github.com/pyg-team/pyg-lib/pull/639))
- Auto-detect CUDA architectures from PyTorch via `torch.cuda.get_arch_list()` at build time instead of hardcoding them in CMake, overridable via `TORCH_CUDA_ARCH_LIST` env var ([#616](https://github.com/pyg-team/pyg-lib/pull/616))
- Added `--compress-mode=size` to CUDA compiler flags to reduce binary size ([#624](https://github.com/pyg-team/pyg-lib/pull/624))
- Moved `libpyg.so` from `site-packages/` to `site-packages/pyg_lib/` ([#635](https://github.com/pyg-team/pyg-lib/pull/635))
- Excluded `libcudart` and `libnvrtc` from wheels ([#648](https://github.com/pyg-team/pyg-lib/pull/648))

### Deprecated

### Removed

- Dropped support for PyTorch 2.8 ([#628](https://github.com/pyg-team/pyg-lib/pull/628))
- Dropped support for CUDA architectures below `sm_60` (required by cuCollections) ([#624](https://github.com/pyg-team/pyg-lib/pull/624))

### Fixed

- Fixed the Windows + CUDA 13.0 (`cu130`) build for PyTorch 2.10/2.11 by defining `WIN32_LEAN_AND_MEAN`, which prevents the Windows `#define small char` macro from colliding with PyTorch's `CUDACachingAllocator.h` ([#672](https://github.com/pyg-team/pyg-lib/pull/672))
- Fixed build with `clang++` by upgrading `cuCollections` and `cccl` submodules ([#645](https://github.com/pyg-team/pyg-lib/pull/645))

### Security

## [0.6.0] - 2026-03-24

### Added

- Added PyTorch 2.11 support ([#608](https://github.com/pyg-team/pyg-lib/pull/608))
- Added Python 3.14 support ([#581](https://github.com/pyg-team/pyg-lib/pull/581), [#582](https://github.com/pyg-team/pyg-lib/pull/582), [#583](https://github.com/pyg-team/pyg-lib/pull/583))
- Migrated `rusty1s/pytorch_spline_conv` to `pyg-lib` ([#566](https://github.com/pyg-team/pyg-lib/pull/566), [#567](https://github.com/pyg-team/pyg-lib/pull/567), [#568](https://github.com/pyg-team/pyg-lib/pull/568), [#569](https://github.com/pyg-team/pyg-lib/pull/569), [#570](https://github.com/pyg-team/pyg-lib/pull/570), [#572](https://github.com/pyg-team/pyg-lib/pull/572))
- Migrated `rusty1s/pytorch_cluster` to `pyg-lib` ([#585](https://github.com/pyg-team/pyg-lib/pull/585), [#586](https://github.com/pyg-team/pyg-lib/pull/586), [#587](https://github.com/pyg-team/pyg-lib/pull/587), [#588](https://github.com/pyg-team/pyg-lib/pull/588), [#589](https://github.com/pyg-team/pyg-lib/pull/589), [#590](https://github.com/pyg-team/pyg-lib/pull/590), [#591](https://github.com/pyg-team/pyg-lib/pull/591), [#592](https://github.com/pyg-team/pyg-lib/pull/592), [#593](https://github.com/pyg-team/pyg-lib/pull/593), [#594](https://github.com/pyg-team/pyg-lib/pull/594), [#595](https://github.com/pyg-team/pyg-lib/pull/595))
- Added CUDA 13.0 support on Windows ([#580](https://github.com/pyg-team/pyg-lib/pull/580))
- Added PyTorch 2.10 support ([#561](https://github.com/pyg-team/pyg-lib/pull/561))
- Added PyTorch 2.9 support ([#536](https://github.com/pyg-team/pyg-lib/pull/536))
- Added macOS 11 support ([#558](https://github.com/pyg-team/pyg-lib/pull/558))

### Removed

- Removed CUDA 11.8 support ([#556](https://github.com/pyg-team/pyg-lib/pull/556))
- Removed PyTorch 2.6 and 2.7 support ([#556](https://github.com/pyg-team/pyg-lib/pull/556))

## [0.5.0] - 2025-10-14

### Added

- Added support for `manylinux_2_28` wheels built with CUDA in nightly releases ([#496](https://github.com/pyg-team/pyg-lib/pull/496))
- Added support for `manylinux_2_28` wheels in nightly releases ([#480](https://github.com/pyg-team/pyg-lib/pull/480))
- Added CUDA 13.0 support ([#509](https://github.com/pyg-team/pyg-lib/pull/509), [#511](https://github.com/pyg-team/pyg-lib/pull/511))
- Added CUDA 12.9 support ([#494](https://github.com/pyg-team/pyg-lib/pull/494))
- Added PyTorch 2.8 support ([#494](https://github.com/pyg-team/pyg-lib/pull/494))
- Added PyTorch 2.7 support ([#442](https://github.com/pyg-team/pyg-lib/pull/442))
- Added CUDA >= 12.6 support ([#431](https://github.com/pyg-team/pyg-lib/pull/431))
- Added PyTorch 2.5 support ([#360](https://github.com/pyg-team/pyg-lib/pull/338))
- Added PyTorch 2.4 support ([#338](https://github.com/pyg-team/pyg-lib/pull/338))
- Added PyTorch 2.3 support ([#322](https://github.com/pyg-team/pyg-lib/pull/322))
- Added Windows support ([#315](https://github.com/pyg-team/pyg-lib/pull/315))
- Added macOS Apple Silicon support ([#310](https://github.com/pyg-team/pyg-lib/pull/310))

### Changed

### Removed

- Removed Support for PyTorch 1.13-2.5 ([#532](https://github.com/pyg-team/pyg-lib/pull/532))
- Dropped Python 3.9 support ([#525](https://github.com/pyg-team/pyg-lib/pull/525))
- Dropped Python 3.8 support ([#356](https://github.com/pyg-team/pyg-lib/pull/356))
- Removed linking to Python ([#462](https://github.com/pyg-team/pyg-lib/pull/462))

## [0.4.0] - 2024-02-07

### Added

- Added PyTorch 2.2 support ([#294](https://github.com/pyg-team/pyg-lib/pull/294))
- Added `softmax_csr` implementation ([#264](https://github.com/pyg-team/pyg-lib/pull/264), [#282](https://github.com/pyg-team/pyg-lib/pull/282))
- Added support for edge-level sampling ([#280](https://github.com/pyg-team/pyg-lib/pull/280))
- Added support for `bfloat16` data type in `segment_matmul` and `grouped_matmul` (CPU only) ([#272](https://github.com/pyg-team/pyg-lib/pull/272))

### Changed

- Dropped the MKL code path when sampling neighbors with `replace=False` since it does not correctly prevent duplicates ([#275](https://github.com/pyg-team/pyg-lib/pull/275))
- Added `--biased` parameter to run benchmarks for biased sampling ([#267](https://github.com/pyg-team/pyg-lib/pull/267))
- Improved speed of biased sampling ([#270](https://github.com/pyg-team/pyg-lib/pull/270))
- Fixed `grouped_matmul` when tensors are not contiguous ([#290](https://github.com/pyg-team/pyg-lib/pull/290))

### Removed

## [0.3.0] - 2023-10-11

### Added

- Added PyTorch 2.1 support ([#256](https://github.com/pyg-team/pyg-lib/pull/256))
- Added low-level support for distributed neighborhood sampling ([#246](https://github.com/pyg-team/pyg-lib/pull/246), [#252](https://github.com/pyg-team/pyg-lib/pull/252), [#253](https://github.com/pyg-team/pyg-lib/pull/253), [#254](https://github.com/pyg-team/pyg-lib/pull/254))
- Added support for homogeneous and heterogeneous biased neighborhood sampling ([#247](https://github.com/pyg-team/pyg-lib/pull/247), [#251](https://github.com/pyg-team/pyg-lib/pull/251))
- Added dispatch for XPU device in `index_sort` ([#243](https://github.com/pyg-team/pyg-lib/pull/243))
- Added `metis` partitioning ([#229](https://github.com/pyg-team/pyg-lib/pull/229))
- Enable `hetero_neighbor_samplee` to work in parallel ([#211](https://github.com/pyg-team/pyg-lib/pull/211))

### Changed

- Fixed vector-based mapping issue in `Mapping` ([#244](https://github.com/pyg-team/pyg-lib/pull/244))
- Fixed performance issues reported by Coverity Tool ([#240](https://github.com/pyg-team/pyg-lib/pull/240))
- Updated `cutlass` version for speed boosts in `segment_matmul` and `grouped_matmul` ([#235](https://github.com/pyg-team/pyg-lib/pull/235))
- Drop nested tensor wrapper for `grouped_matmul` implementation ([#226](https://github.com/pyg-team/pyg-lib/pull/226))
- Added `generate_range_of_ints` function (it uses MKL library in order to generate ints) to RandintEngine class ([#222](https://github.com/pyg-team/pyg-lib/pull/222))
- Fixed TorchScript support in `grouped_matmul` ([#220](https://github.com/pyg-team/pyg-lib/pull/220))

### Removed

## [0.2.0] - 2023-03-22

### Added

- Added PyTorch 2.0 support ([#214](https://github.com/pyg-team/pyg-lib/pull/214))
- `neighbor_sample` routines now also return information about the number of sampled nodes/edges per layer ([#197](https://github.com/pyg-team/pyg-lib/pull/197))
- Added `index_sort` implementation ([#181](https://github.com/pyg-team/pyg-lib/pull/181), [#192](https://github.com/pyg-team/pyg-lib/pull/192))
- Added `triton>=2.0` support ([#171](https://github.com/pyg-team/pyg-lib/pull/171))
- Added `bias` term to `grouped_matmul` and `segment_matmul` ([#161](https://github.com/pyg-team/pyg-lib/pull/161))
- Added `sampled_op` implementation ([#156](https://github.com/pyg-team/pyg-lib/pull/156), [#159](https://github.com/pyg-team/pyg-lib/pull/159), [#160](https://github.com/pyg-team/pyg-lib/pull/160))

### Changed

- Improved `[segment|grouped]_matmul` GPU implementation by reducing launch overheads ([#213](https://github.com/pyg-team/pyg-lib/pull/213))
- Sample the nodes with the same timestamp as seed nodes ([#187](https://github.com/pyg-team/pyg-lib/pull/187))
- Added `write-csv` (saves benchmark results as csv file) and `libraries` (determines which libraries will be used in benchmark) parameters ([#167](https://github.com/pyg-team/pyg-lib/pull/167))
- Enable benchmarking of neighbor sampler on temporal graphs ([#165](https://github.com/pyg-team/pyg-lib/pull/165))
- Improved `[segment|grouped]_matmul` CPU implementation via `at::matmul_out` and MKL BLAS `gemm_batch` ([#146](https://github.com/pyg-team/pyg-lib/pull/146), [#172](https://github.com/pyg-team/pyg-lib/pull/172))

### Removed

## [0.1.0] - 2022-11-28

### Added

- Added PyTorch 1.13 support ([#145](https://github.com/pyg-team/pyg-lib/pull/145))
- Added native PyTorch support for `grouped_matmul` ([#137](https://github.com/pyg-team/pyg-lib/pull/137))
- Added `fused_scatter_reduce` operation for multiple reductions ([#141](https://github.com/pyg-team/pyg-lib/pull/141), [#142](https://github.com/pyg-team/pyg-lib/pull/142))
- Added `triton` dependency ([#133](https://github.com/pyg-team/pyg-lib/pull/133), [#134](https://github.com/pyg-team/pyg-lib/pull/134))
- Enable `pytest` testing ([#132](https://github.com/pyg-team/pyg-lib/pull/132))
- Added C++-based autograd and TorchScript support for `segment_matmul` ([#120](https://github.com/pyg-team/pyg-lib/pull/120), [#122](https://github.com/pyg-team/pyg-lib/pull/122))
- Allow overriding `time` for seed nodes via `seed_time` in `neighbor_sample` ([#118](https://github.com/pyg-team/pyg-lib/pull/118))
- Added `[segment|grouped]_matmul` CPU implementation ([#111](https://github.com/pyg-team/pyg-lib/pull/111))
- Added `temporal_strategy` option to `neighbor_sample` ([#114](https://github.com/pyg-team/pyg-lib/pull/114))
- Added benchmarking tool (Google Benchmark) along with `pyg::sampler::Mapper` benchmark example ([#101](https://github.com/pyg-team/pyg-lib/pull/101))
- Added CSC mode to `pyg::sampler::neighbor_sample` and `pyg::sampler::hetero_neighbor_sample` ([#95](https://github.com/pyg-team/pyg-lib/pull/95), [#96](https://github.com/pyg-team/pyg-lib/pull/96))
- Speed up `pyg::sampler::neighbor_sample` via `IndexTracker` implementation ([#84](https://github.com/pyg-team/pyg-lib/pull/84))
- Added `pyg::sampler::hetero_neighbor_sample` implementation ([#90](https://github.com/pyg-team/pyg-lib/pull/90), [#92](https://github.com/pyg-team/pyg-lib/pull/92), [#94](https://github.com/pyg-team/pyg-lib/pull/94), [#97](https://github.com/pyg-team/pyg-lib/pull/97), [#98](https://github.com/pyg-team/pyg-lib/pull/98), [#99](https://github.com/pyg-team/pyg-lib/pull/99), [#102](https://github.com/pyg-team/pyg-lib/pull/102), [#110](https://github.com/pyg-team/pyg-lib/pull/110))
- Added `pyg::utils::to_vector` implementation ([#88](https://github.com/pyg-team/pyg-lib/pull/88))
- Added support for PyTorch 1.12 ([#57](https://github.com/pyg-team/pyg-lib/pull/57), [#58](https://github.com/pyg-team/pyg-lib/pull/58))
- Added `grouped_matmul` and `segment_matmul` CUDA implementations via `cutlass` ([#51](https://github.com/pyg-team/pyg-lib/pull/51), [#56](https://github.com/pyg-team/pyg-lib/pull/56), [#61](https://github.com/pyg-team/pyg-lib/pull/61), [#64](https://github.com/pyg-team/pyg-lib/pull/64), [#69](https://github.com/pyg-team/pyg-lib/pull/69), [#73](https://github.com/pyg-team/pyg-lib/pull/73), [#123](https://github.com/pyg-team/pyg-lib/pull/123))
- Added `pyg::sampler::neighbor_sample` implementation ([#54](https://github.com/pyg-team/pyg-lib/pull/54), [#76](https://github.com/pyg-team/pyg-lib/pull/76), [#77](https://github.com/pyg-team/pyg-lib/pull/77), [#78](https://github.com/pyg-team/pyg-lib/pull/78), [#80](https://github.com/pyg-team/pyg-lib/pull/80), [#81](https://github.com/pyg-team/pyg-lib/pull/81)), [#85](https://github.com/pyg-team/pyg-lib/pull/85), [#86](https://github.com/pyg-team/pyg-lib/pull/86), [#87](https://github.com/pyg-team/pyg-lib/pull/87), [#89](https://github.com/pyg-team/pyg-lib/pull/89))
- Added `pyg::sampler::Mapper` utility for mapping global to local node indices ([#45](https://github.com/pyg-team/pyg-lib/pull/45), [#83](https://github.com/pyg-team/pyg-lib/pull/83))
- Added benchmark script ([#45](https://github.com/pyg-team/pyg-lib/pull/45), [#79](https://github.com/pyg-team/pyg-lib/pull/79), [#82](https://github.com/pyg-team/pyg-lib/pull/82), [#91](https://github.com/pyg-team/pyg-lib/pull/91), [#93](https://github.com/pyg-team/pyg-lib/pull/93), [#106](https://github.com/pyg-team/pyg-lib/pull/106))
- Added download script for benchmark data ([#44](https://github.com/pyg-team/pyg-lib/pull/44))
- Added `biased sampling` utils ([#38](https://github.com/pyg-team/pyg-lib/pull/38))
- Added `CHANGELOG.md` ([#39](https://github.com/pyg-team/pyg-lib/pull/39))
- Added `pyg.subgraph()` ([#31](https://github.com/pyg-team/pyg-lib/pull/31))
- Added nightly builds ([#28](https://github.com/pyg-team/pyg-lib/pull/28), [#36](https://github.com/pyg-team/pyg-lib/pull/36))
- Added `rand` CPU engine ([#26](https://github.com/pyg-team/pyg-lib/pull/26), [#29](https://github.com/pyg-team/pyg-lib/pull/29), [#32](https://github.com/pyg-team/pyg-lib/pull/32), [#33](https://github.com/pyg-team/pyg-lib/pull/33))
- Added `pyg.random_walk()` ([#21](https://github.com/pyg-team/pyg-lib/pull/21), [#24](https://github.com/pyg-team/pyg-lib/pull/24), [#25](https://github.com/pyg-team/pyg-lib/pull/25))
- Added documentation via `readthedocs` ([#19](https://github.com/pyg-team/pyg-lib/pull/19), [#20](https://github.com/pyg-team/pyg-lib/pull/29))
- Added code coverage report ([#15](https://github.com/pyg-team/pyg-lib/pull/15), [#16](https://github.com/pyg-team/pyg-lib/pull/16), [#17](https://github.com/pyg-team/pyg-lib/pull/17), [#18](https://github.com/pyg-team/pyg-lib/pull/18))
- Added `CMakeExtension` support ([#14](https://github.com/pyg-team/pyg-lib/pull/14))
- Added test suite via `gtest` ([#13](https://github.com/pyg-team/pyg-lib/pull/13))
- Added `clang-format` linting via `pre-commit` ([#12](https://github.com/pyg-team/pyg-lib/pull/12))
- Added `CMake` support ([#5](https://github.com/pyg-team/pyg-lib/pull/5))
- Added `pyg.cuda_version()` ([#4](https://github.com/pyg-team/pyg-lib/pull/4))

### Changed

- Allow different types for graph and timestamp data ([#143](https://github.com/pyg-team/pyg-lib/pull/143))
- Fixed dispatcher in `hetero_neighbor_sample` ([#125](https://github.com/pyg-team/pyg-lib/pull/125))
- Require sorted neighborhoods according to time in temporal sampling ([#108](https://github.com/pyg-team/pyg-lib/pull/108))
- Only sample neighbors with a strictly earlier timestamp than the seed node ([#104](https://github.com/pyg-team/pyg-lib/pull/104))
- Prevent absolute paths in wheel ([#75](https://github.com/pyg-team/pyg-lib/pull/75))
- Improved installation instructions ([#68](https://github.com/pyg-team/pyg-lib/pull/68))
- Replaced std::unordered_map with a faster phmap::flat_hash_map ([#65](https://github.com/pyg-team/pyg-lib/pull/65))
- Fixed versions of `checkout` and `setup-python` in CI ([#52](https://github.com/pyg-team/pytorch_geometric/pull/52))
- Make use of the `pyg_sphinx_theme` documentation template ([#47](https://github.com/pyg-team/pyg-lib/pull/47))
- Auto-compute number of threads and blocks in CUDA kernels ([#41](https://github.com/pyg-team/pyg-lib/pull/41))
- Optional return types in `pyg.subgraph()` ([#40](https://github.com/pyg-team/pyg-lib/pull/40))
- Absolute headers ([#30](https://github.com/pyg-team/pyg-lib/pull/30))
- Use `at::equal` rather than `at::all` in tests ([#37](https://github.com/pyg-team/pyg-lib/pull/37))
- Build `*.so` extension on Mac instead of `*.dylib`([#107](https://github.com/pyg-team/pyg-lib/pull/107))
