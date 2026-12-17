#pragma once

#include <ATen/ATen.h>

#include <string>

#include "pyg_lib/csrc/utils/string.h"

namespace pyg {
namespace ops {

enum class ReductionType { SUM, MEAN, MUL, DIV, MIN, MAX };

inline ReductionType to_reduction_type(const reduction_string_t& reduce) {
  if (reduce == "sum" || reduce == "add")
    return ReductionType::SUM;
  if (reduce == "mean")
    return ReductionType::MEAN;
  if (reduce == "mul")
    return ReductionType::MUL;
  if (reduce == "div")
    return ReductionType::DIV;
  if (reduce == "min")
    return ReductionType::MIN;
  if (reduce == "max")
    return ReductionType::MAX;
  TORCH_CHECK(false, "Got unsupported reduction '", std::string(reduce), "'");
}

inline bool has_arg(ReductionType reduce) {
  return reduce == ReductionType::MIN || reduce == ReductionType::MAX;
}

// Dispatches over the reductions supported by segment operators.
#define PYG_DISPATCH_SEGMENT_REDUCTION_TYPES(reduce, ...)             \
  [&] {                                                               \
    switch (reduce) {                                                 \
      case pyg::ops::ReductionType::SUM: {                            \
        static constexpr auto REDUCE = pyg::ops::ReductionType::SUM;  \
        return __VA_ARGS__();                                         \
      }                                                               \
      case pyg::ops::ReductionType::MEAN: {                           \
        static constexpr auto REDUCE = pyg::ops::ReductionType::MEAN; \
        return __VA_ARGS__();                                         \
      }                                                               \
      case pyg::ops::ReductionType::MIN: {                            \
        static constexpr auto REDUCE = pyg::ops::ReductionType::MIN;  \
        return __VA_ARGS__();                                         \
      }                                                               \
      case pyg::ops::ReductionType::MAX: {                            \
        static constexpr auto REDUCE = pyg::ops::ReductionType::MAX;  \
        return __VA_ARGS__();                                         \
      }                                                               \
      default:                                                        \
        TORCH_CHECK(false, "Unsupported reduction for segment");      \
    }                                                                 \
  }()

// Dispatches over the reductions natively supported by scatter kernels
// ("mean" is computed on top of "sum").
#define PYG_DISPATCH_SCATTER_REDUCTION_TYPES(reduce, ...)            \
  [&] {                                                              \
    switch (reduce) {                                                \
      case pyg::ops::ReductionType::SUM: {                           \
        static constexpr auto REDUCE = pyg::ops::ReductionType::SUM; \
        return __VA_ARGS__();                                        \
      }                                                              \
      case pyg::ops::ReductionType::MUL: {                           \
        static constexpr auto REDUCE = pyg::ops::ReductionType::MUL; \
        return __VA_ARGS__();                                        \
      }                                                              \
      case pyg::ops::ReductionType::MIN: {                           \
        static constexpr auto REDUCE = pyg::ops::ReductionType::MIN; \
        return __VA_ARGS__();                                        \
      }                                                              \
      case pyg::ops::ReductionType::MAX: {                           \
        static constexpr auto REDUCE = pyg::ops::ReductionType::MAX; \
        return __VA_ARGS__();                                        \
      }                                                              \
      default:                                                       \
        TORCH_CHECK(false, "Unsupported reduction for scatter");     \
    }                                                                \
  }()

// Broadcasts `src` to `sizes`, aligning its first dimension with `dim` in
// case `src` is one-dimensional.
inline at::Tensor broadcast_to(at::Tensor src,
                               at::IntArrayRef sizes,
                               int64_t dim) {
  const auto ndim = static_cast<int64_t>(sizes.size());
  if (src.dim() == 1)
    for (int64_t i = 0; i < dim; ++i)
      src = src.unsqueeze(0);
  for (int64_t i = src.dim(); i < ndim; ++i)
    src = src.unsqueeze(-1);
  return src.expand(sizes);
}

}  // namespace ops
}  // namespace pyg
