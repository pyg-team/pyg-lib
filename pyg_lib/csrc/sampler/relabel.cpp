#include "relabel.h"

#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/library.h>

namespace pyg {
namespace sampler {

std::tuple<at::Tensor, at::Tensor> relabel(const at::Tensor& col,
                                           const at::Tensor& idx) {
  static auto op = c10::Dispatcher::singleton()
                       .findSchemaOrThrow("pyg::relabel", "")
                       .typed<decltype(relabel)>();
  return op.call(col, idx);
}

std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, at::Tensor>
relabel_one_hop(const at::Tensor& rowptr,
                const at::Tensor& col,
                const std::optional<at::Tensor>& value,
                const at::Tensor& idx,
                bool bipartite) {
  static auto op = c10::Dispatcher::singleton()
                       .findSchemaOrThrow("pyg::relabel_one_hop", "")
                       .typed<decltype(relabel_one_hop)>();
  return op.call(rowptr, col, value, idx, bipartite);
}

TORCH_LIBRARY_FRAGMENT(pyg, m) {
  m.def(TORCH_SELECTIVE_SCHEMA(
      "pyg::relabel(Tensor col, Tensor idx) -> (Tensor, Tensor)"));
  m.def(TORCH_SELECTIVE_SCHEMA(
      "pyg::relabel_one_hop(Tensor rowptr, Tensor col, Tensor? value, "
      "Tensor idx, bool bipartite) -> (Tensor, Tensor, Tensor?, Tensor)"));
}

}  // namespace sampler
}  // namespace pyg
