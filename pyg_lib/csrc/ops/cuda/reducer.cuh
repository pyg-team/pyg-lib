#pragma once

// Ported from `rusty1s/pytorch_scatter` (MIT License).

#include <ATen/ATen.h>
#include <ATen/OpMathType.h>
#include <ATen/cuda/detail/TensorInfo.cuh>

#include <limits>
#include <type_traits>

#include "pyg_lib/csrc/ops/cuda/shuffle.cuh"
#include "pyg_lib/csrc/utils/reduction.h"

namespace pyg {
namespace ops {

#define PYG_FULL_MASK 0xffffffff

// Reuse the existing shuffle overloads for reduction, and bit-cast reduced
// floating-point types for the indexed shuffle used by SpMM.
template <typename T>
__device__ __inline__ T shfl_sync(const warp_mask_t mask,
                                  const T var,
                                  const int src_lane) {
  if constexpr (std::is_same_v<T, at::Half> ||
                std::is_same_v<T, at::BFloat16>) {
    T out;
    out.x = static_cast<unsigned short>(
        shfl_sync(mask, static_cast<unsigned int>(var.x), src_lane));
    return out;
  } else {
#ifdef USE_ROCM
    return __shfl(var, src_lane);
#else
    return __shfl_sync(mask, var, src_lane);
#endif
  }
}

template <typename T>
__device__ __inline__ T shfl_down_sync(const warp_mask_t mask,
                                       const T var,
                                       const unsigned int delta) {
  return SHFL_DOWN_SYNC(mask, var, delta);
}

template <typename scalar_t, ReductionType REDUCE>
struct CUDAReducer {
  using opmath_t = at::opmath_type<scalar_t>;

  static inline __host__ __device__ scalar_t init() {
    if (REDUCE == ReductionType::MUL || REDUCE == ReductionType::DIV)
      return static_cast<scalar_t>(1);
    else if (REDUCE == ReductionType::MIN)
      return std::numeric_limits<scalar_t>::max();
    else if (REDUCE == ReductionType::MAX)
      return std::numeric_limits<scalar_t>::lowest();
    else
      return static_cast<scalar_t>(0);
  }

  static inline __host__ __device__ void update(scalar_t* val,
                                                scalar_t new_val) {
    if (REDUCE == ReductionType::SUM || REDUCE == ReductionType::MEAN)
      *val = *val + new_val;
    else if (REDUCE == ReductionType::MUL)
      *val = *val * new_val;
    else if (REDUCE == ReductionType::DIV)
      *val = *val / new_val;
    else if ((REDUCE == ReductionType::MIN &&
              static_cast<opmath_t>(new_val) < static_cast<opmath_t>(*val)) ||
             (REDUCE == ReductionType::MAX &&
              static_cast<opmath_t>(new_val) > static_cast<opmath_t>(*val))) {
      *val = new_val;
    }
  }

  static inline __host__ __device__ void update(scalar_t* val,
                                                scalar_t new_val,
                                                int64_t* arg,
                                                int64_t new_arg) {
    if (REDUCE == ReductionType::SUM || REDUCE == ReductionType::MEAN)
      *val = *val + new_val;
    else if (REDUCE == ReductionType::MUL)
      *val = *val * new_val;
    else if (REDUCE == ReductionType::DIV)
      *val = *val / new_val;
    else if ((REDUCE == ReductionType::MIN &&
              static_cast<opmath_t>(new_val) < static_cast<opmath_t>(*val)) ||
             (REDUCE == ReductionType::MAX &&
              static_cast<opmath_t>(new_val) > static_cast<opmath_t>(*val))) {
      *val = new_val;
      *arg = new_arg;
    }
  }

  static inline __host__ __device__ void write(scalar_t* address,
                                               scalar_t val,
                                               int64_t* arg_address,
                                               int64_t arg,
                                               int64_t count) {
    if (REDUCE == ReductionType::SUM || REDUCE == ReductionType::MUL ||
        REDUCE == ReductionType::DIV)
      *address = val;
    else if (REDUCE == ReductionType::MEAN)
      *address = val / static_cast<scalar_t>(count > 0 ? count : 1);
    else if (REDUCE == ReductionType::MIN || REDUCE == ReductionType::MAX) {
      if (count > 0) {
        *address = val;
        *arg_address = arg;
      } else {
        *address = static_cast<scalar_t>(0);
      }
    }
  }
};

}  // namespace ops
}  // namespace pyg
