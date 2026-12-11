#pragma once

#include <ATen/ATen.h>
#include <ATen/core/Dict.h>
#include "pyg_lib/csrc/macros.h"
#include "pyg_lib/csrc/utils/types.h"

#include <tuple>
#include <vector>

namespace pyg {
namespace sampler {

// Performs heterogeneous mini-batch sampling as described in the
// "Heterogeneous Graph Transformer" paper (https://arxiv.org/abs/2003.01332).
// Graph connectivity is given in CSC format via `colptr_dict` and `row_dict`,
// keyed by relation types of the form `"src__rel__dst"`.
// Returns the sampled node indices per node type, and the sampled (local)
// `row`, `col` and edge indices per relation type.
PYG_API std::tuple<c10::Dict<node_type, at::Tensor>,
                   c10::Dict<rel_type, at::Tensor>,
                   c10::Dict<rel_type, at::Tensor>,
                   c10::Dict<rel_type, at::Tensor>>
hgt_sample(const c10::Dict<rel_type, at::Tensor>& colptr_dict,
           const c10::Dict<rel_type, at::Tensor>& row_dict,
           const c10::Dict<node_type, at::Tensor>& input_node_dict,
           const c10::Dict<node_type, std::vector<int64_t>>& num_samples_dict,
           int64_t num_hops);

}  // namespace sampler
}  // namespace pyg
