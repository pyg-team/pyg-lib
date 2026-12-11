#pragma once

// Ported from `rusty1s/pytorch_scatter` (MIT License).

#include <ATen/ATen.h>
#include <ATen/cuda/detail/TensorInfo.cuh>

#include <limits>

#include "pyg_lib/csrc/ops/cuda/shuffle.cuh"
#include "pyg_lib/csrc/utils/reduction.h"

namespace pyg {
namespace ops {

#define PYG_FULL_MASK 0xffffffff

template <typename scalar_t, ReductionType REDUCE>
struct CUDAReducer {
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
    else if ((REDUCE == ReductionType::MIN && new_val < *val) ||
             (REDUCE == ReductionType::MAX && new_val > *val)) {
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
    else if ((REDUCE == ReductionType::MIN && new_val < *val) ||
             (REDUCE == ReductionType::MAX && new_val > *val)) {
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
