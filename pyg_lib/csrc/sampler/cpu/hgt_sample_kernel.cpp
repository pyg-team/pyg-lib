// Ported from `rusty1s/pytorch_sparse` (MIT License).

#include <ATen/ATen.h>
#include <torch/library.h>

#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "pyg_lib/csrc/random/cpu/rand_engine.h"
#include "pyg_lib/csrc/utils/cpu/convert.h"
#include "pyg_lib/csrc/utils/types.h"

namespace pyg {
namespace sampler {

namespace {

// Nodes with a larger neighborhood only contribute a random subset of
// `MAX_NEIGHBORS` neighbors to the budget.
constexpr int64_t MAX_NEIGHBORS = 50;

using Generator = pyg::random::RandintEngine<int64_t>;

std::pair<int64_t, int64_t> col_range(const int64_t* colptr,
                                      int64_t num_cols,
                                      int64_t num_edges,
                                      int64_t w) {
  TORCH_CHECK(w >= 0 && w < num_cols, "Node index out of bounds");
  const auto start = colptr[w], end = colptr[w + 1];
  TORCH_CHECK(start >= 0 && start <= end && end <= num_edges,
              "Invalid colptr range");
  return std::make_pair(start, end);
}

edge_type split(const rel_type& rel) {
  std::vector<std::string> result(3);
  size_t start = 0;
  for (int i = 0; i < 3; ++i) {
    const auto end = rel.find("__", start);
    TORCH_CHECK(i == 2 || end != std::string::npos, "Invalid relation type '",
                rel, "' (expected format: 'src__rel__dst')");
    result[i] = rel.substr(start, end - start);
    start = end + 2;
  }
  return std::make_tuple(result[0], result[1], result[2]);
}

// Samples `num_samples` out of `population` elements without replacement
// (via the Robert Floyd algorithm), or according to `weight` if given.
std::vector<int64_t> choice(int64_t population,
                            int64_t num_samples,
                            Generator& generator,
                            const std::vector<float>* weight = nullptr) {
  std::vector<int64_t> out;
  if (population == 0 || num_samples <= 0)
    return out;

  if (num_samples >= population) {
    out.resize(population);
    for (int64_t i = 0; i < population; ++i)
      out[i] = i;
    return out;
  }

  if (weight != nullptr) {
    const auto weight_tensor = pyg::utils::from_vector<float>(*weight, true);
    const auto sample = at::multinomial(weight_tensor, num_samples, false);
    return pyg::utils::to_vector<int64_t>(sample);
  }

  std::unordered_set<int64_t> samples;
  out.reserve(num_samples);
  for (int64_t i = population - num_samples; i < population; ++i) {
    int64_t sample = generator(0, i + 1);
    if (!samples.insert(sample).second) {
      sample = i;
      samples.insert(sample);
    }
    out.push_back(sample);
  }
  return out;
}

void update_budget_(
    std::unordered_map<node_type, std::unordered_map<int64_t, float>>*
        budget_dict,
    const node_type& type,
    const std::vector<int64_t>& samples,
    const std::unordered_map<std::string, std::unordered_map<int64_t, int64_t>>&
        to_local_node_dict,
    const std::unordered_map<rel_type, edge_type>& to_edge_type,
    const c10::Dict<rel_type, at::Tensor>& colptr_dict,
    const c10::Dict<rel_type, at::Tensor>& row_dict,
    Generator& generator) {
  if (samples.empty())
    return;

  for (const auto& kv : colptr_dict) {
    const auto& rel = kv.key();
    const auto& edge = to_edge_type.at(rel);
    const auto& src_node_type = std::get<0>(edge);
    const auto& dst_node_type = std::get<2>(edge);

    if (type != dst_node_type)
      continue;

    const auto& to_local_src_node = to_local_node_dict.at(src_node_type);
    const auto* colptr_data = kv.value().const_data_ptr<int64_t>();
    const auto* row_data = row_dict.at(rel).const_data_ptr<int64_t>();
    const auto num_cols = kv.value().numel() - 1;
    const auto num_edges = row_dict.at(rel).numel();
    auto& src_budget = budget_dict->at(src_node_type);

    for (const auto& w : samples) {
      const auto [col_start, col_end] =
          col_range(colptr_data, num_cols, num_edges, w);
      if (col_end - col_start > MAX_NEIGHBORS) {
        // There might be same neighbors with large neighborhood sizes.
        // In order to prevent that we fill our budget with many values of low
        // probability, we instead sample a fixed amount without replacement:
        const auto indices =
            choice(col_end - col_start, MAX_NEIGHBORS, generator);
        for (const auto i : indices) {
          const auto v = row_data[col_start + i];
          TORCH_CHECK(v >= 0, "Row index must be non-negative");
          // Only add the neighbor in case we have not yet seen it before:
          if (to_local_src_node.find(v) == to_local_src_node.end())
            src_budget[v] += 1.f / static_cast<float>(MAX_NEIGHBORS);
        }
      } else if (col_end != col_start) {
        const auto inv_deg = 1.f / static_cast<float>(col_end - col_start);
        for (int64_t i = col_start; i < col_end; ++i) {
          const auto v = row_data[i];
          TORCH_CHECK(v >= 0, "Row index must be non-negative");
          // Only add the neighbor in case we have not yet seen it before:
          if (to_local_src_node.find(v) == to_local_src_node.end())
            src_budget[v] += inv_deg;
        }
      }
    }
  }
}

std::vector<int64_t> sample_from(
    const std::unordered_map<int64_t, float>& budget,
    int64_t num_samples,
    Generator& generator) {
  std::vector<int64_t> indices;
  std::vector<float> weights;
  indices.reserve(budget.size());
  weights.reserve(budget.size());
  for (const auto& kv : budget) {
    indices.push_back(kv.first);
    weights.push_back(kv.second * kv.second);
  }

  const auto sample = choice(budget.size(), num_samples, generator, &weights);
  std::vector<int64_t> out(sample.size());
  for (size_t i = 0; i < sample.size(); ++i)
    out[i] = indices[sample[i]];
  return out;
}

std::tuple<c10::Dict<node_type, at::Tensor>,
           c10::Dict<rel_type, at::Tensor>,
           c10::Dict<rel_type, at::Tensor>,
           c10::Dict<rel_type, at::Tensor>>
hgt_sample_kernel(
    const c10::Dict<rel_type, at::Tensor>& colptr_dict,
    const c10::Dict<rel_type, at::Tensor>& row_dict,
    const c10::Dict<node_type, at::Tensor>& input_node_dict,
    const c10::Dict<node_type, std::vector<int64_t>>& num_samples_dict,
    int64_t num_hops) {
  TORCH_CHECK(num_hops >= 0, "'num_hops' needs to be non-negative");
  Generator generator;

  // Create a mapping to convert single string relations to edge type triplets:
  std::unordered_map<rel_type, edge_type> to_edge_type;
  for (const auto& kv : colptr_dict) {
    const auto& rel = kv.key();
    TORCH_CHECK(row_dict.contains(rel), "'row_dict' is missing relation '", rel,
                "'");
    TORCH_CHECK(kv.value().is_cpu() && kv.value().scalar_type() == at::kLong,
                "'colptr_dict' needs to hold CPU tensors of type 'torch.long'");
    TORCH_CHECK(row_dict.at(rel).is_cpu() &&
                    row_dict.at(rel).scalar_type() == at::kLong,
                "'row_dict' needs to hold CPU tensors of type 'torch.long'");
    TORCH_CHECK(kv.value().dim() == 1 && row_dict.at(rel).dim() == 1,
                "CSC tensors need to be one-dimensional");
    to_edge_type[rel] = split(rel);
  }

  // Contiguous copies of all inputs:
  c10::Dict<rel_type, at::Tensor> colptrs, rows;
  for (const auto& kv : colptr_dict) {
    colptrs.insert(kv.key(), kv.value().contiguous());
    rows.insert(kv.key(), row_dict.at(kv.key()).contiguous());
  }

  // Initialize some necessary data structures for the sampling process:
  std::unordered_map<node_type, std::vector<int64_t>> nodes_dict;
  std::unordered_map<node_type, std::unordered_map<int64_t, int64_t>>
      to_local_node_dict;
  std::unordered_map<node_type, std::unordered_map<int64_t, float>> budget_dict;
  for (const auto& kv : num_samples_dict) {
    const auto& type = kv.key();
    TORCH_CHECK(static_cast<int64_t>(kv.value().size()) >= num_hops,
                "'num_samples_dict' needs to hold at least 'num_hops' entries "
                "for node type '",
                type, "'");
    nodes_dict[type];
    to_local_node_dict[type];
    budget_dict[type];
  }
  for (const auto& kv : to_edge_type) {
    for (const auto& type : {std::get<0>(kv.second), std::get<2>(kv.second)}) {
      TORCH_CHECK(num_samples_dict.contains(type),
                  "'num_samples_dict' is missing node type '", type, "'");
    }
  }

  // Add the input nodes to the sampled output nodes (line 1):
  for (const auto& kv : input_node_dict) {
    const auto& type = kv.key();
    TORCH_CHECK(num_samples_dict.contains(type),
                "'num_samples_dict' is missing node type '", type, "'");
    TORCH_CHECK(kv.value().is_cpu() && kv.value().scalar_type() == at::kLong,
                "'input_node_dict' needs to hold CPU tensors of type "
                "'torch.long'");
    TORCH_CHECK(kv.value().dim() == 1,
                "Input node tensors need to be one-dimensional");
    const auto input_node = kv.value().contiguous();
    const auto* input_node_data = input_node.const_data_ptr<int64_t>();

    auto& nodes = nodes_dict.at(type);
    auto& to_local_node = to_local_node_dict.at(type);
    for (int64_t i = 0; i < input_node.numel(); ++i) {
      const auto v = input_node_data[i];
      TORCH_CHECK(v >= 0, "Node index out of bounds");
      to_local_node[v] = nodes.size();
      nodes.push_back(v);
    }
  }

  // Update the budget based on the initial input set (line 3-5):
  for (const auto& kv : nodes_dict) {
    update_budget_(&budget_dict, kv.first, kv.second, to_local_node_dict,
                   to_edge_type, colptrs, rows, generator);
  }

  for (int64_t ell = 0; ell < num_hops; ++ell) {
    std::unordered_map<node_type, std::vector<int64_t>> samples_dict;
    for (auto& kv : budget_dict) {
      const auto& type = kv.first;
      auto& budget = kv.second;
      const auto num_samples = num_samples_dict.at(type)[ell];

      // Sample `num_samples` nodes, according to the budget (line 9-11):
      const auto samples = sample_from(budget, num_samples, generator);
      samples_dict[type] = samples;

      // Add samples to the sampled output nodes, and erase them from the
      // budget (line 13/15):
      auto& nodes = nodes_dict.at(type);
      auto& to_local_node = to_local_node_dict.at(type);
      for (const auto& v : samples) {
        to_local_node[v] = nodes.size();
        nodes.push_back(v);
        budget.erase(v);
      }
    }

    if (ell < num_hops - 1) {
      // Add neighbors of newly sampled nodes to the budget (line 14).
      // Note that we do not need to update the budget in the last iteration.
      for (const auto& kv : samples_dict) {
        update_budget_(&budget_dict, kv.first, kv.second, to_local_node_dict,
                       to_edge_type, colptrs, rows, generator);
      }
    }
  }

  c10::Dict<node_type, at::Tensor> out_node_dict;
  c10::Dict<rel_type, at::Tensor> out_row_dict;
  c10::Dict<rel_type, at::Tensor> out_col_dict;
  c10::Dict<rel_type, at::Tensor> out_edge_dict;

  // Reconstruct the sampled adjacency matrix among the sampled nodes (line 19):
  for (const auto& kv : colptrs) {
    const auto& rel = kv.key();
    const auto& edge = to_edge_type.at(rel);
    const auto& src_node_type = std::get<0>(edge);
    const auto& dst_node_type = std::get<2>(edge);

    const auto* colptr_data = kv.value().const_data_ptr<int64_t>();
    const auto* row_data = rows.at(rel).const_data_ptr<int64_t>();
    const auto num_cols = kv.value().numel() - 1;
    const auto num_edges = rows.at(rel).numel();

    const auto& dst_nodes = nodes_dict.at(dst_node_type);
    const auto& to_local_src_node = to_local_node_dict.at(src_node_type);

    std::vector<int64_t> out_rows, out_cols, out_edges;
    const auto add_edge = [&](int64_t i, int64_t e) {
      const auto it = to_local_src_node.find(row_data[e]);
      if (it != to_local_src_node.end()) {
        out_rows.push_back(it->second);
        out_cols.push_back(i);
        out_edges.push_back(e);
      }
    };

    for (int64_t i = 0; i < static_cast<int64_t>(dst_nodes.size()); ++i) {
      const auto w = dst_nodes[i];
      const auto [col_start, col_end] =
          col_range(colptr_data, num_cols, num_edges, w);
      if (col_end - col_start > MAX_NEIGHBORS) {
        const auto indices =
            choice(col_end - col_start, MAX_NEIGHBORS, generator);
        for (const auto j : indices)
          add_edge(i, col_start + j);
      } else {
        for (int64_t e = col_start; e < col_end; ++e)
          add_edge(i, e);
      }
    }
    out_row_dict.insert(rel, pyg::utils::from_vector<int64_t>(out_rows));
    out_col_dict.insert(rel, pyg::utils::from_vector<int64_t>(out_cols));
    out_edge_dict.insert(rel, pyg::utils::from_vector<int64_t>(out_edges));
  }

  // Generate tensor-valued output node dictionary (line 20):
  for (const auto& kv : nodes_dict) {
    if (!kv.second.empty())
      out_node_dict.insert(kv.first,
                           pyg::utils::from_vector<int64_t>(kv.second));
  }

  return std::make_tuple(out_node_dict, out_row_dict, out_col_dict,
                         out_edge_dict);
}

}  // namespace

// All inputs are dictionaries, so we cannot dispatch based on tensor arguments:
TORCH_LIBRARY_IMPL(pyg, BackendSelect, m) {
  m.impl(TORCH_SELECTIVE_NAME("pyg::hgt_sample"), TORCH_FN(hgt_sample_kernel));
}

}  // namespace sampler
}  // namespace pyg
