#pragma once

#include <ATen/ATen.h>

#include <limits>
#include <vector>

#include "pyg_lib/csrc/utils/reduction.h"

namespace pyg {
namespace ops {

template <typename scalar_t, ReductionType REDUCE>
struct Reducer {
  static inline scalar_t init() {
    if (REDUCE == ReductionType::MUL || REDUCE == ReductionType::DIV)
      return static_cast<scalar_t>(1);
    else if (REDUCE == ReductionType::MIN)
      return std::numeric_limits<scalar_t>::max();
    else if (REDUCE == ReductionType::MAX)
      return std::numeric_limits<scalar_t>::lowest();
    else
      return static_cast<scalar_t>(0);
  }

  static inline void update(scalar_t* val,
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

  static inline void write(scalar_t* address,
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

// Light-weight description of a (possibly non-contiguous) `int64_t` tensor,
// used to map linear indices to memory offsets.
struct IndexInfo {
  explicit IndexInfo(const at::Tensor& tensor)
      : data(tensor.data_ptr<int64_t>()),
        sizes(tensor.sizes().vec()),
        strides(tensor.strides().vec()),
        dims(tensor.dim()) {}

  // Maps the linear index `idx` (in row-major order) to its memory offset.
  inline int64_t offset(int64_t idx) const {
    int64_t out = 0;
    for (int64_t i = dims - 1; i >= 0; --i) {
      out += (idx % sizes[i]) * strides[i];
      idx /= sizes[i];
    }
    return out;
  }

  // Maps the linear row index `idx` of a pointer tensor (which holds one more
  // entry than rows in its last dimension) to its memory offset.
  inline int64_t ptr_offset(int64_t idx) const {
    int64_t out = (idx % (sizes[dims - 1] - 1)) * strides[dims - 1];
    idx /= sizes[dims - 1] - 1;
    for (int64_t i = dims - 2; i >= 0; --i) {
      out += (idx % sizes[i]) * strides[i];
      idx /= sizes[i];
    }
    return out;
  }

  const int64_t* data;
  std::vector<int64_t> sizes;
  std::vector<int64_t> strides;
  int64_t dims;
};

}  // namespace ops
}  // namespace pyg
