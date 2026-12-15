// Ported from `rusty1s/pytorch_sparse` (MIT License).

#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>

#include <map>
#include <set>
#include <tuple>
#include <unordered_set>
#include <vector>

#include "pyg_lib/csrc/random/cpu/rand_engine.h"
#include "pyg_lib/csrc/utils/cpu/convert.h"

namespace pyg {
namespace sampler {

namespace {

std::tuple<at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor>
ego_k_hop_sample_adj_kernel(const at::Tensor& rowptr,
                            const at::Tensor& col,
                            const at::Tensor& idx,
                            int64_t depth,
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
  TORCH_CHECK(depth >= 0, "'depth' needs to be non-negative");

  const auto rowptr_c = rowptr.contiguous();
  const auto col_c = col.contiguous();
  const auto idx_c = idx.contiguous();
  const auto rowptr_data = rowptr_c.const_data_ptr<int64_t>();
  const auto col_data = col_c.const_data_ptr<int64_t>();
  const auto idx_data = idx_c.const_data_ptr<int64_t>();
  const auto num_seeds = idx_c.numel();
  const auto row_range = [&](int64_t v) {
    TORCH_CHECK(v >= 0 && v < rowptr.numel() - 1, "Node index out of bounds");
    const auto start = rowptr_data[v], end = rowptr_data[v + 1];
    TORCH_CHECK(start >= 0 && start <= end && end <= col.numel(),
                "Invalid rowptr range");
    return std::make_pair(start, end);
  };

  auto out_root_n_id = at::empty({num_seeds}, col.options());
  auto out_ptr = at::zeros({num_seeds + 1}, col.options());
  if (num_seeds == 0) {
    return std::make_tuple(
        at::zeros({1}, col.options()), at::empty({0}, col.options()),
        at::empty({0}, col.options()), at::empty({0}, col.options()), out_ptr,
        out_root_n_id);
  }

  std::vector<at::Tensor> out_rowptrs(num_seeds + 1);
  std::vector<at::Tensor> out_cols(num_seeds);
  std::vector<at::Tensor> out_n_ids(num_seeds);
  std::vector<at::Tensor> out_e_ids(num_seeds);
  out_rowptrs[0] = at::zeros({1}, col.options());
  auto out_root_n_id_data = out_root_n_id.data_ptr<int64_t>();

  at::parallel_for(0, num_seeds, 1, [&](int64_t begin, int64_t end) {
    pyg::random::RandintEngine<int64_t> generator;

    for (int64_t g = begin; g < end; ++g) {
      std::set<int64_t> n_id_set;
      n_id_set.insert(idx_data[g]);
      std::vector<int64_t> n_ids;
      n_ids.push_back(idx_data[g]);

      int64_t vec_start = 0, vec_end = n_ids.size();
      for (int64_t d = 0; d < depth && vec_start < vec_end; ++d) {
        for (int64_t i = vec_start; i < vec_end; ++i) {
          const auto [row_start, row_end] = row_range(n_ids[i]);
          const auto row_count = row_end - row_start;
          if (row_count == 0)
            continue;

          const auto add = [&](int64_t e) {
            const auto w = col_data[e];
            // With full neighborhoods, each vertex only needs expanding once.
            if (n_id_set.insert(w).second || num_neighbors >= 0)
              n_ids.push_back(w);
          };

          if (num_neighbors < 0 || (!replace && row_count <= num_neighbors)) {
            for (int64_t e = row_start; e < row_end; ++e)
              add(e);
          } else if (replace) {
            for (int64_t j = 0; j < num_neighbors; ++j)
              add(row_start + generator(0, row_count));
          } else {  // Robert Floyd algorithm.
            std::unordered_set<int64_t> perm;
            for (int64_t j = row_count - num_neighbors; j < row_count; ++j) {
              if (!perm.insert(generator(0, j + 1)).second)
                perm.insert(j);
            }
            for (const auto j : perm)
              add(row_start + j);
          }
        }
        vec_start = vec_end;
        vec_end = n_ids.size();
      }

      n_ids.assign(n_id_set.begin(), n_id_set.end());
      std::map<int64_t, int64_t> n_id_map;
      for (int64_t i = 0; i < static_cast<int64_t>(n_ids.size()); ++i)
        n_id_map[n_ids[i]] = i;

      out_root_n_id_data[g] = n_id_map[idx_data[g]];

      std::vector<int64_t> rowptrs, cols, e_ids;
      for (const auto v : n_ids) {
        const auto [row_start, row_end] = row_range(v);
        for (int64_t e = row_start; e < row_end; ++e) {
          const auto it = n_id_map.find(col_data[e]);
          if (it != n_id_map.end()) {
            cols.push_back(it->second);
            e_ids.push_back(e);
          }
        }
        rowptrs.push_back(cols.size());
      }

      out_rowptrs[g + 1] = pyg::utils::from_vector<int64_t>(rowptrs);
      out_cols[g] = pyg::utils::from_vector<int64_t>(cols);
      out_n_ids[g] = pyg::utils::from_vector<int64_t>(n_ids);
      out_e_ids[g] = pyg::utils::from_vector<int64_t>(e_ids);
    }
  });

  auto out_ptr_data = out_ptr.data_ptr<int64_t>();
  int64_t node_cumsum = 0, edge_cumsum = 0;
  for (int64_t g = 1; g < num_seeds; ++g) {
    node_cumsum += out_n_ids[g - 1].numel();
    edge_cumsum += out_cols[g - 1].numel();
    out_rowptrs[g + 1].add_(edge_cumsum);
    out_cols[g].add_(node_cumsum);
    out_ptr_data[g] = node_cumsum;
    out_root_n_id_data[g] += node_cumsum;
  }
  node_cumsum += out_n_ids[num_seeds - 1].numel();
  out_ptr_data[num_seeds] = node_cumsum;

  return std::make_tuple(at::cat(out_rowptrs, 0), at::cat(out_cols, 0),
                         at::cat(out_n_ids, 0), at::cat(out_e_ids, 0), out_ptr,
                         out_root_n_id);
}

}  // namespace

TORCH_LIBRARY_IMPL(pyg, CPU, m) {
  m.impl(TORCH_SELECTIVE_NAME("pyg::ego_k_hop_sample_adj"),
         TORCH_FN(ego_k_hop_sample_adj_kernel));
}

}  // namespace sampler
}  // namespace pyg
