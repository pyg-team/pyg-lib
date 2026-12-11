#pragma once

#include <ATen/ATen.h>
#include "pyg_lib/csrc/macros.h"

#include <tuple>

namespace pyg {
namespace sampler {

// Samples (at most) `num_neighbors` neighbors for each node in `idx` from the
// graph given by `(rowptr, col)`. If `num_neighbors < 0`, all neighbors are
// taken.
// Returns the sampled adjacency `(rowptr, col)` in local indices, the global
// node indices `n_id` (starting with `idx`), and the sampled edge indices
// `e_id`.
PYG_API std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> sample_adj(
    const at::Tensor& rowptr,
    const at::Tensor& col,
    const at::Tensor& idx,
    int64_t num_neighbors,
    bool replace);

}  // namespace sampler
}  // namespace pyg
