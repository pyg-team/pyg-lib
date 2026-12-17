cmake_minimum_required(VERSION 3.18)
project(pyg)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(WIN32)
  # The Windows SDK's <rpcndr.h> (pulled in by <windows.h>) does
  # `#define small char`, which collides with the parameter named `small` in
  # PyTorch 2.10/2.11's c10/cuda/CUDACachingAllocator.h::StreamSegmentSize ctor
  # (renamed to `small_` in 2.12). CUDA 13's headers newly drag <windows.h> into
  # our .cu translation units, so nvcc 13 sees `bool char` and fails to parse the
  # header. WIN32_LEAN_AND_MEAN stops <windows.h> from pulling in the RPC headers
  # that define `small`, fixing the cu130 build for PyTorch 2.10/2.11.
  add_compile_definitions(WIN32_LEAN_AND_MEAN)
endif()

set(CMAKE_SHARED_LIBRARY_PREFIX "lib")
set(PYG_VERSION 0.11.0)
set(NO_METIS 0)

option(BUILD_TEST "Enable testing" OFF)
option(BUILD_BENCHMARK "Enable benchmarks" OFF)
option(WITH_COV "Enable code coverage" OFF)
option(WITH_CUDA "Enable CUDA support" OFF)

if(NOT WIN32 AND NOT DEFINED USE_CXX11_ABI)
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  execute_process(
      COMMAND ${Python3_EXECUTABLE} "-c"
              "import torch; print(torch.compiled_with_cxx11_abi(),end='');"
      RESULT_VARIABLE _PYTHON_SUCCESS
      OUTPUT_VARIABLE USE_CXX11_ABI)
  # Convert the bool variable to integer.
  if(USE_CXX11_ABI)
    set(USE_CXX11_ABI 1)
  else()
    set(USE_CXX11_ABI 0)
  endif()
  message(STATUS "Using USE_CXX11_ABI set by PyTorch to ${USE_CXX11_ABI}")
else()
  set(USE_CXX11_ABI 0)
endif()

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -D_GLIBCXX_USE_CXX11_ABI=${USE_CXX11_ABI}")

set(WITH_MKL_BLAS 0)
if(USE_MKL_BLAS AND DEFINED BLAS_INCLUDE_DIR)
  find_file(MKL_INCLUDE_FOUND mkl.h ${BLAS_INCLUDE_DIR} NO_DEFAULT_PATH)
  if(MKL_INCLUDE_FOUND)
    set(WITH_MKL_BLAS 1)
  else()
    if(WITH_COV)
      message(FATAL_ERROR "The mkl.h file was not found - pass the correct directory or set USE_MKL_BLAS=OFF.")
    else()
      message(WARNING "The mkl.h file was not found - building pyg-lib without MKL BLAS support.")
    endif()
  endif()
endif()
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/pyg_lib/csrc/config.h.in "${CMAKE_CURRENT_SOURCE_DIR}/pyg_lib/csrc/config.h")

if(WITH_CUDA)
  enable_language(CUDA)
  add_definitions(-DWITH_CUDA)
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr -allow-unsupported-compiler --compress-mode=size")
  if (MSVC)
    # Forward /Zc:__cplusplus to the host compiler (cl.exe) when nvcc compiles
    # .cu files. Without this, MSVC reports __cplusplus=199711L regardless of
    # /std:c++NN, which trips guards inside CUTLASS 3.9 headers (e.g.
    # cutlass::platform::is_unsigned_v in platform.h is gated on raw __cplusplus)
    # and skips the constexpr ctors of `dim3` in CUDA <13's vector_types.h
    # (CUDA 13 added an `_MSC_VER` fallback; CUDA 12.6 still relies on
    # __cplusplus alone). Both make CUTLASS 3.9 sm100 kernel headers fail to
    # compile on Windows.
    # https://learn.microsoft.com/en-us/cpp/build/reference/zc-cplusplus
    #
    # /Zc:preprocessor switches cl.exe to the standard-conforming preprocessor.
    # CCCL 3.x headers (pulled in by torch/CUDA) hard-error on the traditional
    # preprocessor.
    # https://learn.microsoft.com/en-us/cpp/build/reference/zc-preprocessor
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=/Zc:__cplusplus -Xcompiler=/Zc:preprocessor")
    if (CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.4)
      # MSVC reports C3545 in CUTLASS 3.9's CuTe stride.hpp in conformance mode.
      # Work around it for this source until we can use the upstream fix.
      # https://github.com/NVIDIA/cutlass/pull/3198
      set_property(SOURCE pyg_lib/csrc/ops/cuda/matmul_kernel.cu APPEND
                   PROPERTY COMPILE_OPTIONS "-Xcompiler=/permissive")
    endif()
  endif()

  if (NOT "$ENV{EXTERNAL_CUTLASS_INCLUDE_DIR}" STREQUAL "")
    include_directories($ENV{EXTERNAL_CUTLASS_INCLUDE_DIR})
  else()
    set(CUTLASS_DIR third_party/cutlass/include)
    include_directories(${CUTLASS_DIR})
    set(CUTLASS_UTIL_DIR third_party/cutlass/tools/util/include)
    include_directories(${CUTLASS_UTIL_DIR})
  endif()
  set(CUCOLLECTIONS_DIR third_party/cuCollections/include)
  include_directories(${CUCOLLECTIONS_DIR})
endif()

set(CSRC pyg_lib/csrc)
file(GLOB_RECURSE ALL_SOURCES ${CSRC}/*.cpp)
if (WITH_CUDA)
  file(GLOB_RECURSE ALL_SOURCES ${ALL_SOURCES} ${CSRC}/*.cu)
endif()
add_library(${PROJECT_NAME} SHARED ${ALL_SOURCES})
target_include_directories(${PROJECT_NAME} PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_definitions(${PROJECT_NAME} PRIVATE Py_LIMITED_API=0x030B0000)
if(MKL_INCLUDE_FOUND)
    target_include_directories(${PROJECT_NAME} PRIVATE ${BLAS_INCLUDE_DIR})
endif()

if (NOT "$ENV{EXTERNAL_PHMAP_INCLUDE_DIR}" STREQUAL "")
  include_directories($ENV{EXTERNAL_PHMAP_INCLUDE_DIR})
else()
  set(PHMAP_DIR third_party/parallel-hashmap)
  include_directories(${PHMAP_DIR})
  target_include_directories(${PROJECT_NAME} PRIVATE ${PHMAP_DIR})
endif()

if (MSVC)
  # /Zc:__cplusplus makes MSVC report the actual C++ standard via __cplusplus
  # (it otherwise reports 199711L regardless of /std:c++NN). Required so that
  # CUTLASS 3.9 headers gated on raw __cplusplus (e.g. is_unsigned_v in
  # cutlass/platform/platform.h) and CUDA <13's `dim3` constexpr ctors are
  # actually visible. Mirrors the -Xcompiler=/Zc:__cplusplus we add for nvcc.
  # https://learn.microsoft.com/en-us/cpp/build/reference/zc-cplusplus
  #
  # /Zc:preprocessor enables MSVC's standard-conforming preprocessor; required
  # by CCCL 3.x headers that may be pulled in via torch/CUDA includes.
  # https://learn.microsoft.com/en-us/cpp/build/reference/zc-preprocessor
  set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} /DIDXTYPEWIDTH=64 /DREALTYPEWIDTH=32 /Zc:__cplusplus /Zc:preprocessor")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /DIDXTYPEWIDTH=64 /DREALTYPEWIDTH=32 /Zc:__cplusplus /Zc:preprocessor")
else()
  set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -DIDXTYPEWIDTH=64 -DREALTYPEWIDTH=32")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DIDXTYPEWIDTH=64 -DREALTYPEWIDTH=32")
endif()

if (NOT MSVC)
  set(METIS_DIR third_party/METIS)
  target_include_directories(${PROJECT_NAME} PRIVATE ${METIS_DIR}/include)
  set(GKLIB_PATH "${METIS_DIR}/GKlib")
  include(${GKLIB_PATH}/GKlibSystem.cmake)
  # GKlib appends -march=native with GCC, which can make wheels require AVX-512.
  # Remove it from GKlib's flags while preserving user-provided CFLAGS.
  string(REPLACE "-march=native" "" GKLIB_PORTABLE_FLAGS "${GKlib_COPTIONS}")
  string(REPLACE "${GKlib_COPTIONS}" "${GKLIB_PORTABLE_FLAGS}" CMAKE_C_FLAGS "${CMAKE_C_FLAGS}")
  include_directories(${GKLIB_PATH})
  include_directories("${METIS_DIR}/include")
  add_subdirectory("${METIS_DIR}/libmetis")
  target_link_libraries(${PROJECT_NAME} PRIVATE metis)
endif()

find_package(Torch REQUIRED)
if (MSVC)
  # PyTorch's caffe2/public/cuda.cmake (gated on MSVC only) injects
  # `--Werror cross-execution-space-call` into CMAKE_CUDA_FLAGS. CUTLASS 3.9
  # has a longstanding pattern where CUTLASS_HOST_DEVICE templates call
  # __host__-only virtuals — e.g. cutlass::CudaHostAdapter::memsetDevice in
  # cuda_host_adapter.hpp:408 calls the pure-virtual __host__ memsetDeviceImpl.
  # nvcc treats that as a warning by default, but with --Werror it becomes a
  # hard error, breaking matmul_kernel.cu on Windows. Linux builds are unaffected
  # because PyTorch only adds the flag on MSVC. Strip it so we keep nvcc's
  # check as a warning instead of fatal.
  string(REPLACE "--Werror cross-execution-space-call" "" CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS}")
endif()
message("-- TORCH_LIBRARIES: ${TORCH_LIBRARIES}")
target_link_libraries(${PROJECT_NAME} PRIVATE ${TORCH_LIBRARIES})

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(${PROJECT_NAME} PRIVATE OpenMP::OpenMP_CXX)
endif()

if(WITH_CUDA)
  target_include_directories(${PROJECT_NAME} PRIVATE
                             third_party/cccl/thrust
                             third_party/cccl/cub
                             third_party/cccl/libcudacxx/include)
endif()

set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -O0")

if(BUILD_TEST)
  if(WITH_COV)
    set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} --coverage")
  endif()
  include(cmake/test.cmake)
endif()

message("-- CMAKE_BUILD_TYPE: ${CMAKE_BUILD_TYPE}")
message("-- CMAKE_CXX_FLAGS_DEBUG: ${CMAKE_CXX_FLAGS_DEBUG}")
message("-- CMAKE_CXX_FLAGS_RELEASE: ${CMAKE_CXX_FLAGS_RELEASE}")

if(BUILD_BENCHMARK)
  set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE INTERNAL "Disable benchmarking tool tests")
  set(COMPILE_HAVE_GNU_POSIX_REGEX OFF CACHE INTERNAL "Disable GNU POSIX regex compilation check")
  include(cmake/benchmark.cmake)
endif()

if(APPLE)
  set(PYG_INSTALL_RPATH "@loader_path/../torch/lib")
elseif(UNIX)
  set(PYG_INSTALL_RPATH "$ORIGIN/../torch/lib")
endif()

set_target_properties(${PROJECT_NAME} PROPERTIES EXPORT_NAME PyG)
if(PYG_INSTALL_RPATH)
  set_target_properties(${PROJECT_NAME} PROPERTIES
    BUILD_WITH_INSTALL_RPATH ON
    INSTALL_RPATH "${PYG_INSTALL_RPATH}")
endif()

# Cmake creates *.dylib by default, but python expects *.so by default
if (APPLE)
  set_property(TARGET ${PROJECT_NAME} PROPERTY SUFFIX .so)
elseif (MSVC)
  set_property(TARGET ${PROJECT_NAME} PROPERTY SUFFIX .pyd)
endif()
