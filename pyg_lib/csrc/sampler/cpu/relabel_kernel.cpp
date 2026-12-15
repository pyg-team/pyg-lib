// Ported from `rusty1s/pytorch_sparse` (MIT License).

#include <ATen/ATen.h>
#include <torch/library.h>

#include <optional>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "pyg_lib/csrc/utils/cpu/convert.h"

namespace pyg {
namespace sampler {

namespace {

auto indices(const at::Tensor& tensor) {
  TORCH_CHECK(
      tensor.is_cpu() && tensor.scalar_type() == at::kLong && tensor.dim() == 1,
      "Indices must be one-dimensional CPU tensors of type torch.long");
  return tensor.accessor<int64_t, 1>();
}

struct NodeMap {
  std::vector<int64_t> nodes;
  std::unordered_map<int64_t, int64_t> to_local;

  explicit NodeMap(const at::Tensor& idx) {
    const auto seeds = indices(idx);
    // Preserve the seed prefix, even for repeated seeds.
    for (int64_t i = 0; i < idx.numel(); ++i) {
      to_local[seeds[i]] = i;
      nodes.push_back(seeds[i]);
    }
  }

  int64_t insert(int64_t global) {
    const auto [it, added] = to_local.try_emplace(global, nodes.size());
    if (added)
      nodes.push_back(global);
    return it->second;
  }
};

std::tuple<at::Tensor, at::Tensor> relabel_kernel(const at::Tensor& col,
                                                  const at::Tensor& idx) {
  const auto cols = indices(col);
  NodeMap map(idx);
  auto out_col = at::empty(col.sizes(), col.options());
  auto* out = out_col.data_ptr<int64_t>();
  for (int64_t e = 0; e < col.numel(); ++e)
    out[e] = map.insert(cols[e]);

  return std::make_tuple(out_col, pyg::utils::from_vector(map.nodes));
}

std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, at::Tensor>
relabel_one_hop_kernel(const at::Tensor& rowptr,
                       const at::Tensor& col,
                       const std::optional<at::Tensor>& value,
                       const at::Tensor& idx,
                       bool bipartite) {
  const auto ptr = indices(rowptr);
  const auto cols = indices(col);
  TORCH_CHECK(rowptr.numel() > 0, "'rowptr' must be non-empty");
  if (value.has_value()) {
    TORCH_CHECK(
        value->is_cpu() && value->dim() == 1 && value->numel() == col.numel(),
        "'value' must be a one-dimensional CPU tensor matching 'col'");
  }

  NodeMap map(idx);
  std::vector<int64_t> out_ptr{0}, out_col, edge_ids;
  for (int64_t i = 0; i < idx.numel(); ++i) {
    const auto v = map.nodes[i];
    TORCH_CHECK(v >= 0 && v < rowptr.numel() - 1, "Node index out of bounds");
    const auto start = ptr[v], end = ptr[v + 1];
    TORCH_CHECK(start >= 0 && start <= end && end <= col.numel(),
                "Invalid rowptr range");
    for (int64_t e = start; e < end; ++e) {
      out_col.push_back(map.insert(cols[e]));
      if (value.has_value())
        edge_ids.push_back(e);
    }
    out_ptr.push_back(out_col.size());
  }
  if (!bipartite)
    out_ptr.resize(map.nodes.size() + 1, out_col.size());

  std::optional<at::Tensor> out_value;
  if (value.has_value())
    out_value = value->index_select(0, pyg::utils::from_vector(edge_ids));

  return std::make_tuple(pyg::utils::from_vector(out_ptr),
                         pyg::utils::from_vector(out_col), out_value,
                         pyg::utils::from_vector(map.nodes));
}

}  // namespace

TORCH_LIBRARY_IMPL(pyg, CPU, m) {
  m.impl(TORCH_SELECTIVE_NAME("pyg::relabel"), TORCH_FN(relabel_kernel));
  m.impl(TORCH_SELECTIVE_NAME("pyg::relabel_one_hop"),
         TORCH_FN(relabel_one_hop_kernel));
}

}  // namespace sampler
}  // namespace pyg
