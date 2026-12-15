// Ported from `rusty1s/pytorch_sparse` (MIT License).

#include <ATen/ATen.h>
#include <torch/library.h>

#include <algorithm>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "pyg_lib/csrc/random/cpu/rand_engine.h"

namespace pyg {
namespace sampler {

namespace {

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> sample_adj_kernel(
    const at::Tensor& rowptr,
    const at::Tensor& col,
    const at::Tensor& idx,
    int64_t num_neighbors,
    bool replace) {
  TORCH_CHECK(rowptr.is_cpu() && col.is_cpu() && idx.is_cpu(),
              "Inputs need to be CPU tensors");
  TORCH_CHECK(rowptr.scalar_type() == at::kLong &&
                  col.scalar_type() == at::kLong &&
                  idx.scalar_type() == at::kLong,
              "Inputs need to be of type 'torch.long'");
  TORCH_CHECK(rowptr.dim() == 1 && col.dim() == 1 && idx.dim() == 1,
              "Inputs need to be one-dimensional");

  const auto rowptr_c = rowptr.contiguous();
  const auto col_c = col.contiguous();
  const auto idx_c = idx.contiguous();
  const auto rowptr_data = rowptr_c.const_data_ptr<int64_t>();
  const auto col_data = col_c.const_data_ptr<int64_t>();
  const auto idx_data = idx_c.const_data_ptr<int64_t>();
  const auto num_seeds = idx_c.numel();

  auto out_rowptr = at::empty({num_seeds + 1}, rowptr.options());
  auto out_rowptr_data = out_rowptr.data_ptr<int64_t>();
  out_rowptr_data[0] = 0;

  std::vector<std::vector<std::tuple<int64_t, int64_t>>> cols(num_seeds);
  std::vector<int64_t> n_ids;
  std::unordered_map<int64_t, int64_t> n_id_map;
  pyg::random::RandintEngine<int64_t> generator;

  for (int64_t n = 0; n < num_seeds; ++n) {
    const auto i = idx_data[n];
    n_id_map[i] = n;
    n_ids.push_back(i);
  }

  const auto add_neighbor = [&](int64_t i, int64_t e) {
    const auto c = col_data[e];
    TORCH_CHECK(c >= 0, "Column index must be non-negative");
    auto it = n_id_map.find(c);
    if (it == n_id_map.end()) {
      it = n_id_map.emplace(c, n_ids.size()).first;
      n_ids.push_back(c);
    }
    cols[i].push_back(std::make_tuple(it->second, e));
  };

  for (int64_t i = 0; i < num_seeds; ++i) {
    const auto n = idx_data[i];
    TORCH_CHECK(n >= 0 && n < rowptr.numel() - 1, "Node index out of bounds");
    const auto row_start = rowptr_data[n], row_end = rowptr_data[n + 1];
    TORCH_CHECK(
        row_start >= 0 && row_start <= row_end && row_end <= col.numel(),
        "Invalid rowptr range");
    const auto row_count = row_end - row_start;

    if (num_neighbors < 0) {  // No sampling.
      for (int64_t j = 0; j < row_count; ++j)
        add_neighbor(i, row_start + j);
    } else if (replace) {  // Sample with replacement.
      if (row_count > 0) {
        for (int64_t j = 0; j < num_neighbors; ++j)
          add_neighbor(i, row_start + generator(0, row_count));
      }
    } else {  // Sample without replacement via Robert Floyd algorithm.
      std::unordered_set<int64_t> perm;
      if (row_count <= num_neighbors) {
        for (int64_t j = 0; j < row_count; ++j)
          perm.insert(j);
      } else {
        for (int64_t j = row_count - num_neighbors; j < row_count; ++j) {
          if (!perm.insert(generator(0, j + 1)).second)
            perm.insert(j);
        }
      }
      for (const auto p : perm)
        add_neighbor(i, row_start + p);
    }
    out_rowptr_data[i + 1] = out_rowptr_data[i] + cols[i].size();
  }

  const auto E = out_rowptr_data[num_seeds];
  auto out_col = at::empty({E}, col.options());
  auto out_e_id = at::empty({E}, col.options());
  auto out_col_data = out_col.data_ptr<int64_t>();
  auto out_e_id_data = out_e_id.data_ptr<int64_t>();

  int64_t i = 0;
  for (auto& col_vec : cols) {
    std::sort(col_vec.begin(), col_vec.end(),
              [](const std::tuple<int64_t, int64_t>& a,
                 const std::tuple<int64_t, int64_t>& b) {
                return std::get<0>(a) < std::get<0>(b);
              });
    for (const auto& value : col_vec) {
      out_col_data[i] = std::get<0>(value);
      out_e_id_data[i] = std::get<1>(value);
      ++i;
    }
  }

  auto out_n_id =
      at::from_blob(n_ids.data(), {static_cast<int64_t>(n_ids.size())},
                    col.options())
          .clone();

  return std::make_tuple(out_rowptr, out_col, out_n_id, out_e_id);
}

}  // namespace

TORCH_LIBRARY_IMPL(pyg, CPU, m) {
  m.impl(TORCH_SELECTIVE_NAME("pyg::sample_adj"), TORCH_FN(sample_adj_kernel));
}

}  // namespace sampler
}  // namespace pyg
