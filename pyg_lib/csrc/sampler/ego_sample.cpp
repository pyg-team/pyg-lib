#include "ego_sample.h"

#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/library.h>

namespace pyg {
namespace sampler {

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
                     bool replace) {
  at::TensorArg rowptr_arg{rowptr, "rowptr", 0};
  at::TensorArg col_arg{col, "col", 1};
  at::TensorArg idx_arg{idx, "idx", 2};
  at::CheckedFrom c{"ego_k_hop_sample_adj"};

  at::checkAllDefined(c, {rowptr_arg, col_arg, idx_arg});
  at::checkDim(c, rowptr_arg, 1);
  at::checkDim(c, col_arg, 1);
  at::checkDim(c, idx_arg, 1);

  static auto op = c10::Dispatcher::singleton()
                       .findSchemaOrThrow("pyg::ego_k_hop_sample_adj", "")
                       .typed<decltype(ego_k_hop_sample_adj)>();
  return op.call(rowptr, col, idx, depth, num_neighbors, replace);
}

TORCH_LIBRARY_FRAGMENT(pyg, m) {
  m.def(TORCH_SELECTIVE_SCHEMA(
      "pyg::ego_k_hop_sample_adj(Tensor rowptr, Tensor col, Tensor idx, "
      "int depth, int num_neighbors, bool replace=False) "
      "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"));
}

}  // namespace sampler
}  // namespace pyg
