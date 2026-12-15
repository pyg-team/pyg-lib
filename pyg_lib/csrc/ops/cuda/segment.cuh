#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/detail/KernelUtils.h>
#include <ATen/cuda/detail/IndexUtils.cuh>

namespace pyg {
namespace ops {

// Launch the whole grid. Unlike grid-stride kernels, these kernels skip
// output entries if the grid is capped at the number of resident blocks.
inline int segment_blocks(int64_t numel, int threads) {
  return at::cuda::detail::GET_BLOCKS(numel, threads);
}

inline auto segment_index_info(const at::Tensor& src,
                               const at::Tensor& index,
                               const at::Tensor& out) {
  TORCH_CHECK(at::cuda::detail::canUse32BitIndexMath(src) &&
                  at::cuda::detail::canUse32BitIndexMath(index) &&
                  at::cuda::detail::canUse32BitIndexMath(out),
              "Segment inputs are too large for 32-bit indexing");
  return at::cuda::detail::getTensorInfo<int64_t, int>(index);
}

}  // namespace ops
}  // namespace pyg
