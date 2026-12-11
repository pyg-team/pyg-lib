#include "hgt_sample.h"

#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/library.h>

namespace pyg {
namespace sampler {

PYG_API std::tuple<c10::Dict<node_type, at::Tensor>,
                   c10::Dict<rel_type, at::Tensor>,
                   c10::Dict<rel_type, at::Tensor>,
                   c10::Dict<rel_type, at::Tensor>>
hgt_sample(const c10::Dict<rel_type, at::Tensor>& colptr_dict,
           const c10::Dict<rel_type, at::Tensor>& row_dict,
           const c10::Dict<node_type, at::Tensor>& input_node_dict,
           const c10::Dict<node_type, std::vector<int64_t>>& num_samples_dict,
           int64_t num_hops) {
  TORCH_CHECK(num_hops >= 0, "'num_hops' needs to be non-negative");

  static auto op = c10::Dispatcher::singleton()
                       .findSchemaOrThrow("pyg::hgt_sample", "")
                       .typed<decltype(hgt_sample)>();
  return op.call(colptr_dict, row_dict, input_node_dict, num_samples_dict,
                 num_hops);
}

TORCH_LIBRARY_FRAGMENT(pyg, m) {
  m.def(TORCH_SELECTIVE_SCHEMA(
      "pyg::hgt_sample(Dict(str, Tensor) colptr_dict, Dict(str, Tensor) "
      "row_dict, Dict(str, Tensor) input_node_dict, Dict(str, int[]) "
      "num_samples_dict, int num_hops) -> (Dict(str, Tensor), "
      "Dict(str, Tensor), Dict(str, Tensor), Dict(str, Tensor))"));
}

}  // namespace sampler
}  // namespace pyg
