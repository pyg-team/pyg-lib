#pragma once

#include <ATen/ATen.h>
#include "pyg_lib/csrc/macros.h"

#include <optional>
#include <tuple>

namespace pyg {
namespace sampler {

// Returns local column indices and global node IDs, starting with `idx` and
// appending new nodes in order of first occurrence in `col`.
PYG_API std::tuple<at::Tensor, at::Tensor> relabel(const at::Tensor& col,
                                                   const at::Tensor& idx);

// Selects the CSR rows in `idx`, preserving edge order and optional values.
// For a non-bipartite output, nodes added by relabeling receive empty rows.
PYG_API
std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, at::Tensor>
relabel_one_hop(const at::Tensor& rowptr,
                const at::Tensor& col,
                const std::optional<at::Tensor>& value,
                const at::Tensor& idx,
                bool bipartite);

}  // namespace sampler
}  // namespace pyg
