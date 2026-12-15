#pragma once

#include <ATen/ATen.h>
#include "pyg_lib/csrc/macros.h"

#include <tuple>

namespace pyg {
namespace sampler {

// Samples a `depth`-hop ego-network around each node in `idx` from the graph
// given by `(rowptr, col)`, where each node samples (at most) `num_neighbors`
// neighbors per hop (all neighbors if `num_neighbors < 0`). Each ego-network
// is returned as the induced subgraph of its sampled nodes.
// Returns the block-diagonal adjacency `(rowptr, col)` of all ego-networks in
// local indices, the global node indices `n_id`, the edge indices `e_id`, the
// node pointer `ptr` of each ego-network, and the local index of each root
// node `root_n_id`.
PYG_API std::tuple<at::Tensor,
                   at::Tensor,
                   at::Tensor,
                   at::Tensor,
                   at::Tensor,
                   at::Tensor>
ego_k_hop_sample_adj(const at::Tensor& rowptr,
                     const at::Tensor& col,
                     const at::Tensor& idx,
                     int64_t depth,
                     int64_t num_neighbors,
                     bool replace);

}  // namespace sampler
}  // namespace pyg
