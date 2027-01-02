#include <ATen/ATen.h>
#include <ATen/CPUGeneratorImpl.h>
#include <ATen/Parallel.h>
#include <parallel_hashmap/phmap.h>
#include <torch/library.h>

#include "pyg_lib/csrc/random/cpu/rand_engine.h"
#include "pyg_lib/csrc/sampler/cpu/index_tracker.h"
#include "pyg_lib/csrc/sampler/cpu/mapper.h"
#include "pyg_lib/csrc/sampler/cpu/neighbor_kernel.h"
#include "pyg_lib/csrc/utils/cpu/convert.h"
#include "pyg_lib/csrc/utils/types.h"

namespace pyg {
namespace sampler {

namespace {

// Helper classes for bipartite neighbor sampling //////////////////////////////

// `node_t` is either a scalar or a pair of scalars (example_id, node_id):
template <typename node_t,
          typename scalar_t,
          typename temporal_t,
          bool replace,
          bool save_edges,
          bool save_edge_ids,
          bool distributed>
class NeighborSampler {
 public:
  NeighborSampler(const scalar_t* rowptr,
                  const scalar_t* col,
                  const std::string temporal_strategy)
      : rowptr_(rowptr), col_(col), temporal_strategy_(temporal_strategy) {
    TORCH_CHECK(temporal_strategy == "uniform" || temporal_strategy == "last",
                "No valid temporal strategy found");
  }

  void biased_sample(const node_t global_src_node,
                     const scalar_t local_src_node,
                     const at::Tensor& edge_weight,
                     const int64_t count,
                     pyg::sampler::Mapper<node_t, scalar_t>& dst_mapper,
                     pyg::random::RandintEngine<scalar_t>& generator,
                     std::vector<node_t>& out_global_dst_nodes) {
    const auto row_start = rowptr_[to_scalar_t(global_src_node)];
    const auto row_end = rowptr_[to_scalar_t(global_src_node) + 1];

    if ((row_end - row_start == 0) || (count == 0))
      return;

    const auto weight = edge_weight.narrow(0, row_start, row_end - row_start);

    _biased_sample(global_src_node, local_src_node, row_start, row_end, count,
                   weight, dst_mapper, generator, out_global_dst_nodes);
  }

  void uniform_sample(const node_t global_src_node,
                      const scalar_t local_src_node,
                      const int64_t count,
                      pyg::sampler::Mapper<node_t, scalar_t>& dst_mapper,
                      pyg::random::RandintEngine<scalar_t>& generator,
                      std::vector<node_t>& out_global_dst_nodes) {
    const auto row_start = rowptr_[to_scalar_t(global_src_node)];
    const auto row_end = rowptr_[to_scalar_t(global_src_node) + 1];

    if ((row_end - row_start == 0) || (count == 0))
      return;

    _sample(global_src_node, local_src_node, row_start, row_end, count,
            dst_mapper, generator, out_global_dst_nodes);
  }

  void node_temporal_sample(const node_t global_src_node,
                            const scalar_t local_src_node,
                            const int64_t count,
                            const temporal_t seed_time,
                            const temporal_t* time,
                            pyg::sampler::Mapper<node_t, scalar_t>& dst_mapper,
                            pyg::random::RandintEngine<scalar_t>& generator,
                            std::vector<node_t>& out_global_dst_nodes) {
    auto row_start = rowptr_[to_scalar_t(global_src_node)];
    auto row_end = rowptr_[to_scalar_t(global_src_node) + 1];

    if ((row_end - row_start == 0) || (count == 0))
      return;

    // Find new `row_end` such that all neighbors fulfill temporal constraints:
    auto it = std::upper_bound(
        col_ + row_start, col_ + row_end, seed_time,
        [&](const scalar_t& a, const scalar_t& b) { return a < time[b]; });
    row_end = it - col_;

    if (temporal_strategy_ == "last" && count >= 0) {
      row_start = std::max(row_start, (scalar_t)(row_end - count));
    }

    if (row_end - row_start == 0)
      return;

    if (row_end - row_start > 1) {
      TORCH_CHECK(time[col_[row_start]] <= time[col_[row_end - 1]],
                  "Found invalid non-sorted temporal neighborhood");
    }

    _sample(global_src_node, local_src_node, row_start, row_end, count,
            dst_mapper, generator, out_global_dst_nodes);
  }

  void edge_temporal_sample(const node_t global_src_node,
                            const scalar_t local_src_node,
                            const int64_t count,
                            const temporal_t seed_time,
                            const temporal_t* time,
                            pyg::sampler::Mapper<node_t, scalar_t>& dst_mapper,
                            pyg::random::RandintEngine<scalar_t>& generator,
                            std::vector<node_t>& out_global_dst_nodes) {
    auto row_start = rowptr_[to_scalar_t(global_src_node)];
    auto row_end = rowptr_[to_scalar_t(global_src_node) + 1];

    if ((row_end - row_start == 0) || (count == 0))
      return;

    // Find new `row_end` such that all neighbors fulfill temporal constraints:
    auto it = std::upper_bound(
        time + row_start, time + row_end, seed_time,
        [&](const scalar_t& a, const scalar_t& b) { return a < b; });
    row_end = it - time;

    if (temporal_strategy_ == "last" && count >= 0) {
      row_start = std::max(row_start, (scalar_t)(row_end - count));
    }

    if (row_end - row_start == 0)
      return;

    if (row_end - row_start > 1) {
      TORCH_CHECK(time[row_start] <= time[row_end - 1],
                  "Found invalid non-sorted temporal neighborhood");
    }

    _sample(global_src_node, local_src_node, row_start, row_end, count,
            dst_mapper, generator, out_global_dst_nodes);
  }

  // Revisit the sampled rows in local order, including the last frontier.
  // Keep every original edge between sampled nodes, even for relations whose
  // fanout was zero. Sampling with replacement must not duplicate these edges.
  void induce_edges(const std::vector<scalar_t>& src_nodes,
                    const std::vector<scalar_t>& dst_nodes,
                    Mapper<scalar_t, scalar_t>& dst_mapper,
                    const std::vector<int64_t>& src_counts,
                    const std::vector<int64_t>& dst_counts) {
    // Mapper assigns consecutive IDs to unique nodes. Repeated seeds retain
    // their positions in the output, so resolve each ID to its first position.
    std::vector<std::pair<size_t, size_t>> dst_info;
    dst_info.reserve(dst_nodes.size());
    size_t j = 0;
    for (size_t hop = 0; hop < dst_counts.size(); ++hop) {
      for (int64_t n = 0; n < dst_counts[hop]; ++n, ++j) {
        if (static_cast<size_t>(dst_mapper.map(dst_nodes[j])) ==
            dst_info.size())
          dst_info.emplace_back(j, hop);
      }
    }

    size_t i = 0;
    for (size_t hop = 0; hop < src_counts.size(); ++hop) {
      for (int64_t n = 0; n < src_counts[hop]; ++n, ++i) {
        const auto v = src_nodes[i];
        for (auto e = rowptr_[v]; e < rowptr_[v + 1]; ++e) {
          const auto dst = dst_mapper.map(col_[e]);
          if (dst == static_cast<scalar_t>(-1))
            continue;
          const auto [local_dst, dst_hop] = dst_info[dst];
          sampled_rows_.push_back(i);
          sampled_cols_.push_back(local_dst);
          if constexpr (save_edge_ids)
            sampled_edge_ids_.push_back(e);
          // Count the edge when both endpoints are first known. Edges among
          // seeds belong to the first hop, if there is one.
          if (!num_sampled_edges_per_hop.empty()) {
            const auto edge_hop = std::max(hop, dst_hop);
            ++num_sampled_edges_per_hop[edge_hop == 0 ? 0 : edge_hop - 1];
          }
        }
      }
    }
  }

  std::tuple<at::Tensor, at::Tensor, c10::optional<at::Tensor>>
  get_sampled_edges(bool csc = false) {
    const auto row = pyg::utils::from_vector(sampled_rows_);
    const auto col = pyg::utils::from_vector(sampled_cols_);
    c10::optional<at::Tensor> edge_id = c10::nullopt;
    if (save_edge_ids) {
      edge_id = pyg::utils::from_vector(sampled_edge_ids_);
    }
    if (!csc) {
      return std::make_tuple(row, col, edge_id);
    } else {
      return std::make_tuple(col, row, edge_id);
    }
  }

 private:
  inline scalar_t to_scalar_t(const scalar_t& node) { return node; }
  inline scalar_t to_scalar_t(const std::pair<scalar_t, scalar_t>& node) {
    return std::get<1>(node);
  }

  inline scalar_t to_node_t(const scalar_t& node, const scalar_t& ref) {
    return node;
  }
  inline std::pair<scalar_t, scalar_t> to_node_t(
      const scalar_t& node,
      const std::pair<scalar_t, scalar_t>& ref) {
    return {std::get<0>(ref), node};
  }

  void _sample(const node_t global_src_node,
               const scalar_t local_src_node,
               const scalar_t row_start,
               const scalar_t row_end,
               const int64_t count,
               pyg::sampler::Mapper<node_t, scalar_t>& dst_mapper,
               pyg::random::RandintEngine<scalar_t>& generator,
               std::vector<node_t>& out_global_dst_nodes) {
    const auto population = row_end - row_start;

    // Case 1: Sample the full neighborhood:
    if (count < 0 || (!replace && count >= population)) {
      for (scalar_t edge_id = row_start; edge_id < row_end; ++edge_id) {
        add(edge_id, global_src_node, local_src_node, dst_mapper,
            out_global_dst_nodes);
      }
    }

    // Case 2: Sample with replacement:
    else if (replace) {
      if (row_end < (1 << 16)) {
        const auto arr = std::move(
            generator.generate_range_of_ints(row_start, row_end, count));
        for (const auto edge_id : arr)
          add(edge_id, global_src_node, local_src_node, dst_mapper,
              out_global_dst_nodes);
      } else {
        for (int64_t i = 0; i < count; ++i) {
          const auto edge_id = generator(row_start, row_end);
          add(edge_id, global_src_node, local_src_node, dst_mapper,
              out_global_dst_nodes);
        }
      }
    }

    // Case 3: Sample without replacement:
    else {
      auto index_tracker = IndexTracker<scalar_t>(population);
      if (false) {
        // This logic is currently flawed since `arr` is not guaranteed to
        // only contain unique values.
        const auto arr =
            std::move(generator.generate_range_of_ints(0, population, count));
        for (auto i = 0; i < arr.size(); ++i) {
          auto rnd = arr[i];
          if (!index_tracker.try_insert(rnd)) {
            rnd = population - count + i;
            index_tracker.insert(population - count + i);
          }
          const auto edge_id = row_start + rnd;
          add(edge_id, global_src_node, local_src_node, dst_mapper,
              out_global_dst_nodes);
        }
      } else {
        for (auto i = population - count; i < population; ++i) {
          auto rnd = generator(0, i + 1);
          if (!index_tracker.try_insert(rnd)) {
            rnd = i;
            index_tracker.insert(i);
          }
          const auto edge_id = row_start + rnd;
          add(edge_id, global_src_node, local_src_node, dst_mapper,
              out_global_dst_nodes);
        }
      }
    }
  }

  void _biased_sample(const node_t global_src_node,
                      const scalar_t local_src_node,
                      const scalar_t row_start,
                      const scalar_t row_end,
                      const int64_t count,
                      const at::Tensor& weight,
                      pyg::sampler::Mapper<node_t, scalar_t>& dst_mapper,
                      pyg::random::RandintEngine<scalar_t>& generator,
                      std::vector<node_t>& out_global_dst_nodes) {
    const auto population = row_end - row_start;

    // Case 1: Sample the full neighborhood:
    if (count < 0 || (!replace && count >= population)) {
      for (scalar_t edge_id = row_start; edge_id < row_end; ++edge_id) {
        add(edge_id, global_src_node, local_src_node, dst_mapper,
            out_global_dst_nodes);
      }
    }

    // Case 2: Multinomial sampling:
    else {
      at::Tensor index;
      if (replace) {
        // at::multinomial only has good performance for `replace=true`, see:
        // https://github.com/pytorch/pytorch/issues/11931
        index = at::multinomial(weight, count, replace);
      } else {
        // For `replace=false`, we make use of the implementation of the
        // "Weighted Random Sampling" paper:
        // https://utopia.duth.gr/~pefraimi/research/data/2007EncOfAlg.pdf
        const auto rand = at::empty_like(weight).uniform_();
        const auto key = (rand.log() / weight);
        index = std::get<1>(key.topk(count));
      }
      const auto index_data = index.data_ptr<int64_t>();
      for (size_t i = 0; i < index.numel(); ++i) {
        add(row_start + index_data[i], global_src_node, local_src_node,
            dst_mapper, out_global_dst_nodes);
      }
    }
  }

  inline void add(const scalar_t edge_id,
                  const node_t global_src_node,
                  const scalar_t local_src_node,
                  pyg::sampler::Mapper<node_t, scalar_t>& dst_mapper,
                  std::vector<node_t>& out_global_dst_nodes) {
    const auto global_dst_node_value = col_[edge_id];
    const auto global_dst_node =
        to_node_t(global_dst_node_value, global_src_node);

    // In the distributed sampling case, we do not perform any mapping:
    if constexpr (distributed) {
      out_global_dst_nodes.push_back(global_dst_node);
      if (save_edge_ids) {
        sampled_edge_ids_.push_back(edge_id);
      }
      return;
    }

    const auto res = dst_mapper.insert(global_dst_node);
    if (res.second) {  // not yet sampled.
      out_global_dst_nodes.push_back(global_dst_node);
    }
    if (save_edges) {
      num_sampled_edges_per_hop[num_sampled_edges_per_hop.size() - 1]++;
      sampled_rows_.push_back(local_src_node);
      sampled_cols_.push_back(res.first);
      if (save_edge_ids) {
        sampled_edge_ids_.push_back(edge_id);
      }
    }
  }

  const scalar_t* rowptr_;
  const scalar_t* col_;
  const std::string temporal_strategy_;
  std::vector<scalar_t> sampled_rows_;
  std::vector<scalar_t> sampled_cols_;
  std::vector<scalar_t> sampled_edge_ids_;

 public:
  std::vector<int64_t> num_sampled_edges_per_hop;
};

// Homogeneous neighbor sampling ///////////////////////////////////////////////

template <bool replace,
          bool directed,
          bool disjoint,
          bool return_edge_id,
          bool distributed>
std::tuple<at::Tensor,
           at::Tensor,
           at::Tensor,
           c10::optional<at::Tensor>,
           std::vector<int64_t>,
           std::vector<int64_t>,
           std::vector<int64_t>>
sample(const at::Tensor& rowptr,
       const at::Tensor& col,
       const at::Tensor& seed,
       const std::vector<int64_t>& num_neighbors,
       const c10::optional<at::Tensor>& node_time,
       const c10::optional<at::Tensor>& edge_time,
       const c10::optional<at::Tensor>& seed_time,
       const c10::optional<at::Tensor>& edge_weight,
       const bool csc,
       const std::string temporal_strategy) {
  TORCH_CHECK(directed || !disjoint,
              "Induced sampling (directed=False) requires disjoint=False");
  TORCH_CHECK(directed || !distributed,
              "Distributed sampling requires directed=True");
  TORCH_CHECK(!node_time.has_value() || disjoint,
              "Temporal sampling needs to create disjoint subgraphs");
  TORCH_CHECK(!edge_time.has_value() || disjoint,
              "Temporal sampling needs to create disjoint subgraphs");
  TORCH_CHECK(!(node_time.has_value() && edge_time.has_value()),
              "Only one of node-level or edge-level sampling is supported ");

  TORCH_CHECK(rowptr.is_contiguous(), "Non-contiguous 'rowptr'");
  TORCH_CHECK(col.is_contiguous(), "Non-contiguous 'col'");
  TORCH_CHECK(seed.is_contiguous(), "Non-contiguous 'seed'");
  if (node_time.has_value()) {
    TORCH_CHECK(node_time.value().is_contiguous(),
                "Non-contiguous 'node_time'");
  }
  if (edge_time.has_value()) {
    TORCH_CHECK(edge_time.value().is_contiguous(),
                "Non-contiguous 'edge_time'");
    TORCH_CHECK(seed_time.has_value(), "Seed time needs to be specified");
  }
  if (seed_time.has_value()) {
    TORCH_CHECK(seed_time.value().is_contiguous(),
                "Non-contiguous 'seed_time'");
  }
  TORCH_CHECK(!(node_time.has_value() && edge_weight.has_value()),
              "Biased node temporal sampling not yet supported");
  TORCH_CHECK(!(edge_time.has_value() && edge_weight.has_value()),
              "Biased edge temporal sampling not yet supported");

  at::Tensor out_row, out_col, out_node_id;
  c10::optional<at::Tensor> out_edge_id = c10::nullopt;
  std::vector<int64_t> num_sampled_nodes_per_hop;
  std::vector<int64_t> num_sampled_edges_per_hop;
  std::vector<int64_t> cumsum_neighbors_per_node =
      distributed ? std::vector<int64_t>(1, seed.size(0))
                  : std::vector<int64_t>();

  AT_DISPATCH_INTEGRAL_TYPES(seed.scalar_type(), "sample_kernel", [&] {
    typedef std::pair<scalar_t, scalar_t> pair_scalar_t;
    typedef std::conditional_t<!disjoint, scalar_t, pair_scalar_t> node_t;
    // TODO(zeyuan): Do not force int64_t for time type.
    typedef int64_t temporal_t;
    typedef NeighborSampler<node_t, scalar_t, temporal_t, replace, directed,
                            return_edge_id, distributed>
        NeighborSamplerImpl;

    pyg::random::RandintEngine<scalar_t> generator;

    std::vector<node_t> sampled_nodes;
    auto mapper = Mapper<node_t, scalar_t>(/*num_nodes=*/rowptr.size(0) - 1);
    auto sampler =
        NeighborSamplerImpl(rowptr.data_ptr<scalar_t>(),
                            col.data_ptr<scalar_t>(), temporal_strategy);
    std::vector<temporal_t> seed_times;

    const auto seed_data = seed.data_ptr<scalar_t>();
    if constexpr (!disjoint) {
      sampled_nodes = pyg::utils::to_vector<scalar_t>(seed);
      mapper.fill(seed);
    } else {
      for (size_t i = 0; i < seed.numel(); ++i) {
        sampled_nodes.push_back({i, seed_data[i]});
        mapper.insert({i, seed_data[i]});
      }
      if (seed_time.has_value()) {
        const auto seed_time_data = seed_time.value().data_ptr<temporal_t>();
        for (size_t i = 0; i < seed.numel(); ++i) {
          seed_times.push_back(seed_time_data[i]);
        }
      } else if (node_time.has_value()) {
        const auto time_data = node_time.value().data_ptr<temporal_t>();
        for (size_t i = 0; i < seed.numel(); ++i) {
          seed_times.push_back(time_data[seed_data[i]]);
        }
      }
    }

    num_sampled_nodes_per_hop.push_back(seed.numel());

    size_t begin = 0, end = seed.size(0);
    for (size_t ell = 0; ell < num_neighbors.size(); ++ell) {
      const auto count = num_neighbors[ell];
      sampler.num_sampled_edges_per_hop.push_back(0);
      if (edge_weight.has_value()) {
        for (size_t i = begin; i < end; ++i) {
          sampler.biased_sample(
              /*global_src_node=*/sampled_nodes[i],
              /*local_src_node=*/i,
              /*edge_weight=*/edge_weight.value(),
              /*count=*/count,
              /*dst_mapper=*/mapper,
              /*generator=*/generator,
              /*out_global_dst_nodes=*/sampled_nodes);
          if constexpr (distributed)
            cumsum_neighbors_per_node.push_back(sampled_nodes.size());
        }
      } else if (!node_time.has_value() && !edge_time.has_value()) {
        for (size_t i = begin; i < end; ++i) {
          sampler.uniform_sample(
              /*global_src_node=*/sampled_nodes[i],
              /*local_src_node=*/i,
              /*count=*/count,
              /*dst_mapper=*/mapper,
              /*generator=*/generator,
              /*out_global_dst_nodes=*/sampled_nodes);
          if constexpr (distributed)
            cumsum_neighbors_per_node.push_back(sampled_nodes.size());
        }
      } else if constexpr (!std::is_scalar<node_t>::value) {  // Temporal:
        if (edge_time.has_value()) {
          const auto edge_time_data = edge_time.value().data_ptr<temporal_t>();
          for (size_t i = begin; i < end; ++i) {
            const auto batch_idx = sampled_nodes[i].first;
            sampler.edge_temporal_sample(
                /*global_src_node=*/sampled_nodes[i],
                /*local_src_node=*/i,
                /*count=*/count,
                /*seed_time=*/seed_times[batch_idx],
                /*time=*/edge_time_data,
                /*dst_mapper=*/mapper,
                /*generator=*/generator,
                /*out_global_dst_nodes=*/sampled_nodes);
            if constexpr (distributed)
              cumsum_neighbors_per_node.push_back(sampled_nodes.size());
          }
        } else {
          const auto node_time_data = node_time.value().data_ptr<temporal_t>();
          for (size_t i = begin; i < end; ++i) {
            const auto batch_idx = sampled_nodes[i].first;
            sampler.node_temporal_sample(
                /*global_src_node=*/sampled_nodes[i],
                /*local_src_node=*/i,
                /*count=*/count,
                /*seed_time=*/seed_times[batch_idx],
                /*time=*/node_time_data,
                /*dst_mapper=*/mapper,
                /*generator=*/generator,
                /*out_global_dst_nodes=*/sampled_nodes);
            if constexpr (distributed)
              cumsum_neighbors_per_node.push_back(sampled_nodes.size());
          }
        }
      }
      begin = end, end = sampled_nodes.size();
      num_sampled_nodes_per_hop.push_back(end - begin);
    }

    out_node_id = pyg::utils::from_vector(sampled_nodes);
    if constexpr (!directed && !disjoint && !distributed) {
      sampler.induce_edges(sampled_nodes, sampled_nodes, mapper,
                           num_sampled_nodes_per_hop,
                           num_sampled_nodes_per_hop);
    }
    std::tie(out_row, out_col, out_edge_id) = sampler.get_sampled_edges(csc);
    num_sampled_edges_per_hop = sampler.num_sampled_edges_per_hop;
  });

  return std::make_tuple(out_row, out_col, out_node_id, out_edge_id,
                         num_sampled_nodes_per_hop, num_sampled_edges_per_hop,
                         cumsum_neighbors_per_node);
}

// Heterogeneous neighbor sampling /////////////////////////////////////////////

// Keep the frequently updated counters of adjacent groups on separate cache
// lines, including on CPUs with 128-byte lines.
template <typename scalar_t>
struct alignas(128) GroupRandintEngine : pyg::random::RandintEngine<scalar_t> {
  using pyg::random::RandintEngine<scalar_t>::RandintEngine;
};

template <bool replace,
          bool directed,
          bool disjoint,
          bool return_edge_id,
          bool distributed>
std::tuple<c10::Dict<rel_type, at::Tensor>,
           c10::Dict<rel_type, at::Tensor>,
           c10::Dict<node_type, at::Tensor>,
           c10::optional<c10::Dict<rel_type, at::Tensor>>,
           c10::Dict<node_type, std::vector<int64_t>>,
           c10::Dict<rel_type, std::vector<int64_t>>>
sample(const std::vector<node_type>& node_types,
       const std::vector<edge_type>& edge_types,
       const c10::Dict<rel_type, at::Tensor>& rowptr_dict,
       const c10::Dict<rel_type, at::Tensor>& col_dict,
       const c10::Dict<node_type, at::Tensor>& seed_dict,
       const c10::Dict<rel_type, std::vector<int64_t>>& num_neighbors_dict,
       const c10::optional<c10::Dict<node_type, at::Tensor>>& node_time_dict,
       const c10::optional<c10::Dict<rel_type, at::Tensor>>& edge_time_dict,
       const c10::optional<c10::Dict<node_type, at::Tensor>>& seed_time_dict,
       const c10::optional<c10::Dict<rel_type, at::Tensor>>& edge_weight_dict,
       const bool csc,
       const std::string temporal_strategy) {
  TORCH_CHECK(directed || !disjoint,
              "Induced sampling (directed=False) requires disjoint=False");
  TORCH_CHECK(!node_time_dict.has_value() || disjoint,
              "Node temporal sampling needs to create disjoint subgraphs");
  TORCH_CHECK(!edge_time_dict.has_value() || disjoint,
              "Edge temporal sampling needs to create disjoint subgraphs");
  TORCH_CHECK(!(node_time_dict.has_value() && edge_time_dict.has_value()),
              "Only one of node-level or edge-level sampling is supported ");

  for (const auto& kv : rowptr_dict) {
    const at::Tensor& rowptr = kv.value();
    TORCH_CHECK(rowptr.is_cpu(), "'rowptr' must be a CPU tensor");
    TORCH_CHECK(rowptr.is_contiguous(), "Non-contiguous 'rowptr'");
  }
  for (const auto& kv : col_dict) {
    const at::Tensor& col = kv.value();
    TORCH_CHECK(col.is_cpu(), "'col' must be a CPU tensor");
    TORCH_CHECK(col.is_contiguous(), "Non-contiguous 'col'");
  }
  for (const auto& kv : seed_dict) {
    const at::Tensor& seed = kv.value();
    TORCH_CHECK(seed.is_cpu(), "'seed' must be a CPU tensor");
    TORCH_CHECK(seed.is_contiguous(), "Non-contiguous 'seed'");
  }
  if (node_time_dict.has_value()) {
    for (const auto& kv : node_time_dict.value()) {
      const at::Tensor& time = kv.value();
      TORCH_CHECK(time.is_contiguous(), "Non-contiguous 'node_time'");
    }
  }
  if (edge_time_dict.has_value()) {
    for (const auto& kv : edge_time_dict.value()) {
      const at::Tensor& time = kv.value();
      TORCH_CHECK(time.is_contiguous(), "Non-contiguous 'edge_time'");
    }
    TORCH_CHECK(seed_time_dict.has_value(), "Seed time needs to be specified");
  }
  if (seed_time_dict.has_value()) {
    for (const auto& kv : seed_time_dict.value()) {
      const at::Tensor& seed_time = kv.value();
      TORCH_CHECK(seed_time.is_contiguous(), "Non-contiguous 'seed_time'");
    }
  }
  TORCH_CHECK(!(node_time_dict.has_value() && edge_weight_dict.has_value()),
              "Biased temporal sampling not yet supported");
  TORCH_CHECK(!(edge_time_dict.has_value() && edge_weight_dict.has_value()),
              "Biased temporal sampling not yet supported");

  c10::Dict<rel_type, at::Tensor> out_row_dict, out_col_dict;
  c10::Dict<node_type, at::Tensor> out_node_id_dict;
  c10::optional<c10::Dict<node_type, at::Tensor>> out_edge_id_dict;
  if (return_edge_id) {
    out_edge_id_dict = c10::Dict<rel_type, at::Tensor>();
  } else {
    out_edge_id_dict = c10::nullopt;
  }
  std::unordered_map<node_type, std::vector<int64_t>>
      num_sampled_nodes_per_hop_map;
  c10::Dict<node_type, std::vector<int64_t>> num_sampled_nodes_per_hop_dict;
  c10::Dict<rel_type, std::vector<int64_t>> num_sampled_edges_per_hop_dict;

  TORCH_CHECK(!seed_dict.empty() || !rowptr_dict.empty(),
              "Expected at least one seed or edge type");
  const auto scalar_type = seed_dict.empty()
                               ? rowptr_dict.begin()->value().scalar_type()
                               : seed_dict.begin()->value().scalar_type();
  AT_DISPATCH_INTEGRAL_TYPES(scalar_type, "hetero_sample_kernel", [&] {
    typedef std::pair<scalar_t, scalar_t> pair_scalar_t;
    typedef std::conditional_t<!disjoint, scalar_t, pair_scalar_t> node_t;
    typedef int64_t temporal_t;
    typedef NeighborSampler<node_t, scalar_t, temporal_t, replace, directed,
                            return_edge_id, distributed>
        NeighborSamplerImpl;

    phmap::flat_hash_map<node_type, size_t> num_nodes_dict;
    for (const auto& k : edge_types) {
      const auto num_nodes = rowptr_dict.at(to_rel_type(k)).size(0) - 1;
      num_nodes_dict[!csc ? std::get<0>(k) : std::get<2>(k)] = num_nodes;
    }

    size_t L = 0;  // num_layers.
    phmap::flat_hash_map<node_type, std::vector<node_t>> sampled_nodes_dict;
    phmap::flat_hash_map<node_type, Mapper<node_t, scalar_t>> mapper_dict;
    phmap::flat_hash_map<edge_type, NeighborSamplerImpl> sampler_dict;
    phmap::flat_hash_map<node_type, std::pair<size_t, size_t>> slice_dict;
    std::vector<scalar_t> seed_times;

    for (const auto& k : node_types) {
      // Destination-only types may contain nodes beyond the largest seed.
      // Leave their sizes unknown so Mapper uses a hash table.
      const auto N = num_nodes_dict.count(k) > 0 ? num_nodes_dict.at(k) : 0;
      sampled_nodes_dict[k];  // Initialize empty vector.
      num_sampled_nodes_per_hop_map.insert({k, std::vector<int64_t>(1, 0)});
      mapper_dict.insert({k, Mapper<node_t, scalar_t>(N)});
      slice_dict[k] = {0, 0};
    }

    const bool parallel = at::get_num_threads() > 1 && edge_types.size() > 1;
    std::vector<std::vector<edge_type>> threads_edge_types;

    for (const auto& k : edge_types) {
      L = std::max(L, num_neighbors_dict.at(to_rel_type(k)).size());
      sampler_dict.insert(
          {k, NeighborSamplerImpl(
                  rowptr_dict.at(to_rel_type(k)).data_ptr<scalar_t>(),
                  col_dict.at(to_rel_type(k)).data_ptr<scalar_t>(),
                  temporal_strategy)});

      if (parallel) {
        // Each thread is assigned edge types that have the same dst node
        // type. Thanks to this, each thread will operate on a separate mapper
        // and separate sampler.
        bool added = false;
        const auto dst = !csc ? std::get<2>(k) : std::get<0>(k);
        for (auto& e : threads_edge_types) {
          if ((!csc ? std::get<2>(e[0]) : std::get<0>(e[0])) == dst) {
            e.push_back(k);
            added = true;
            break;
          }
        }
        if (!added)
          threads_edge_types.push_back({k});
      }
    }
    if (!parallel) {  // One thread handles all edge types.
      threads_edge_types.push_back({edge_types});
    }

    // Each group owns its mutable buffer across all hops. Seed private CPU
    // generators in group order so refills also ignore worker scheduling.
    const auto num_groups = threads_edge_types.size();
    std::vector<GroupRandintEngine<scalar_t>> generators;
    generators.reserve(num_groups);
    if (num_groups == 1) {
      generators.emplace_back();  // Preserve the serial RNG sequence.
    } else {
      const auto seed = at::empty({}, at::kLong).random_().item<int64_t>();
      for (size_t j = 0; j < num_groups; ++j)
        generators.emplace_back(
            at::make_generator<at::CPUGeneratorImpl>(seed + j));
    }

    scalar_t batch_idx = 0;
    for (const auto& kv : seed_dict) {
      const at::Tensor& seed = kv.value();
      slice_dict[kv.key()] = {0, seed.size(0)};

      if constexpr (!disjoint) {
        sampled_nodes_dict[kv.key()] = pyg::utils::to_vector<scalar_t>(seed);
        mapper_dict.at(kv.key()).fill(seed);
      } else {
        auto& sampled_nodes = sampled_nodes_dict.at(kv.key());
        auto& mapper = mapper_dict.at(kv.key());
        const auto seed_data = seed.data_ptr<scalar_t>();
        for (size_t i = 0; i < seed.numel(); ++i) {
          sampled_nodes.push_back({batch_idx, seed_data[i]});
          mapper.insert({batch_idx, seed_data[i]});
          batch_idx++;
        }
        if (seed_time_dict.has_value()) {
          const at::Tensor& seed_time = seed_time_dict.value().at(kv.key());
          const auto seed_time_data = seed_time.data_ptr<scalar_t>();
          seed_times.reserve(seed_times.size() + seed.numel());
          for (size_t i = 0; i < seed.numel(); ++i) {
            seed_times.push_back(seed_time_data[i]);
          }
        } else if (node_time_dict.has_value()) {
          const at::Tensor& time = node_time_dict.value().at(kv.key());
          const auto time_data = time.data_ptr<scalar_t>();
          seed_times.reserve(seed_times.size() + seed.numel());
          for (size_t i = 0; i < seed.numel(); ++i) {
            seed_times.push_back(time_data[seed_data[i]]);
          }
        }
      }

      num_sampled_nodes_per_hop_map.at(kv.key())[0] =
          sampled_nodes_dict.at(kv.key()).size();
    }

    size_t begin, end;
    for (size_t ell = 0; ell < L; ++ell) {
      phmap::flat_hash_map<node_type, std::vector<node_t>>
          dst_sampled_nodes_dict;
      if (parallel) {
        for (const auto& k : threads_edge_types) {  // Initialize empty vectors.
          dst_sampled_nodes_dict[!csc ? std::get<2>(k[0]) : std::get<0>(k[0])];
        }
      }
      at::parallel_for(
          0, threads_edge_types.size(), 1, [&](size_t _s, size_t _e) {
            for (auto j = _s; j < _e; ++j) {
              auto& generator = generators[j];
              for (const auto& k : threads_edge_types[j]) {
                const auto src = !csc ? std::get<0>(k) : std::get<2>(k);
                const auto dst = !csc ? std::get<2>(k) : std::get<0>(k);
                const auto& fanout = num_neighbors_dict.at(to_rel_type(k));
                const auto count = ell < fanout.size() ? fanout[ell] : 0;
                auto& src_sampled_nodes = sampled_nodes_dict.at(src);
                auto& dst_sampled_nodes = parallel
                                              ? dst_sampled_nodes_dict.at(dst)
                                              : sampled_nodes_dict.at(dst);
                auto& dst_mapper = mapper_dict.at(dst);
                auto& sampler = sampler_dict.at(k);
                size_t begin, end;
                std::tie(begin, end) = slice_dict.at(src);

                sampler.num_sampled_edges_per_hop.push_back(0);

                if (edge_weight_dict.has_value() &&
                    edge_weight_dict.value().contains(to_rel_type(k))) {
                  const at::Tensor& edge_weight =
                      edge_weight_dict.value().at(to_rel_type(k));
                  for (size_t i = begin; i < end; ++i) {
                    sampler.biased_sample(
                        /*global_src_node=*/src_sampled_nodes[i],
                        /*local_src_node=*/i,
                        /*edge_weight=*/edge_weight,
                        /*count=*/count,
                        /*dst_mapper=*/dst_mapper,
                        /*generator=*/generator,
                        /*out_global_dst_nodes=*/dst_sampled_nodes);
                  }
                } else if ((!node_time_dict.has_value() ||
                            !node_time_dict.value().contains(dst)) &&
                           (!edge_time_dict.has_value() ||
                            !edge_time_dict.value().contains(to_rel_type(k)))) {
                  for (size_t i = begin; i < end; ++i) {
                    sampler.uniform_sample(
                        /*global_src_node=*/src_sampled_nodes[i],
                        /*local_src_node=*/i,
                        /*count=*/count,
                        /*dst_mapper=*/dst_mapper,
                        /*generator=*/generator,
                        /*out_global_dst_nodes=*/dst_sampled_nodes);
                  }
                } else if constexpr (!std::is_scalar<node_t>::value) {
                  if (edge_time_dict.has_value() &&
                      edge_time_dict.value().contains(to_rel_type(k))) {
                    // Edge-level temporal sampling:
                    const at::Tensor& edge_time =
                        edge_time_dict.value().at(to_rel_type(k));
                    const auto edge_time_data =
                        edge_time.data_ptr<temporal_t>();
                    for (size_t i = begin; i < end; ++i) {
                      const auto batch_idx = src_sampled_nodes[i].first;
                      sampler.edge_temporal_sample(
                          /*global_src_node=*/src_sampled_nodes[i],
                          /*local_src_node=*/i,
                          /*count=*/count,
                          /*seed_time=*/seed_times[batch_idx],
                          /*time=*/edge_time_data,
                          /*dst_mapper=*/dst_mapper,
                          /*generator=*/generator,
                          /*out_global_dst_nodes=*/dst_sampled_nodes);
                    }
                  } else {
                    // Node-level temporal sampling:
                    const at::Tensor& dst_time = node_time_dict.value().at(dst);
                    const auto dst_time_data = dst_time.data_ptr<temporal_t>();
                    for (size_t i = begin; i < end; ++i) {
                      const auto batch_idx = src_sampled_nodes[i].first;
                      sampler.node_temporal_sample(
                          /*global_src_node=*/src_sampled_nodes[i],
                          /*local_src_node=*/i,
                          /*count=*/count,
                          /*seed_time=*/seed_times[batch_idx],
                          /*time=*/dst_time_data,
                          /*dst_mapper=*/dst_mapper,
                          /*generator=*/generator,
                          /*out_global_dst_nodes=*/dst_sampled_nodes);
                    }
                  }
                }
              }
            }
          });

      if (parallel) {
        for (auto& dst_sampled : dst_sampled_nodes_dict) {
          std::copy(dst_sampled.second.begin(), dst_sampled.second.end(),
                    std::back_inserter(sampled_nodes_dict[dst_sampled.first]));
        }
      }
      for (const auto& k : node_types) {
        slice_dict[k] = {slice_dict.at(k).second,
                         sampled_nodes_dict.at(k).size()};
        num_sampled_nodes_per_hop_map.at(k).push_back(slice_dict.at(k).second -
                                                      slice_dict.at(k).first);
      }
    }

    for (const auto& k : node_types) {
      out_node_id_dict.insert(
          k, pyg::utils::from_vector(sampled_nodes_dict.at(k)));
      num_sampled_nodes_per_hop_dict.insert(
          k, num_sampled_nodes_per_hop_map.at(k));
    }

    for (const auto& k : edge_types) {
      auto& sampler = sampler_dict.at(k);
      if constexpr (!directed && !disjoint) {
        const auto& src = !csc ? std::get<0>(k) : std::get<2>(k);
        const auto& dst = !csc ? std::get<2>(k) : std::get<0>(k);
        sampler.induce_edges(sampled_nodes_dict.at(src),
                             sampled_nodes_dict.at(dst), mapper_dict.at(dst),
                             num_sampled_nodes_per_hop_map.at(src),
                             num_sampled_nodes_per_hop_map.at(dst));
      }
      const auto edges = sampler.get_sampled_edges(csc);
      out_row_dict.insert(to_rel_type(k), std::get<0>(edges));
      out_col_dict.insert(to_rel_type(k), std::get<1>(edges));
      num_sampled_edges_per_hop_dict.insert(to_rel_type(k),
                                            sampler.num_sampled_edges_per_hop);
      if (return_edge_id) {
        out_edge_id_dict.value().insert(to_rel_type(k),
                                        std::get<2>(edges).value());
      }
    }
  });

  return std::make_tuple(out_row_dict, out_col_dict, out_node_id_dict,
                         out_edge_id_dict, num_sampled_nodes_per_hop_dict,
                         num_sampled_edges_per_hop_dict);
}

// Dispatcher //////////////////////////////////////////////////////////////////

#define DISPATCH_SAMPLE(replace, directed, disjoint, return_edge_id, ...) \
  if (replace && directed && disjoint && return_edge_id)                  \
    return sample<true, true, true, true, false>(__VA_ARGS__);            \
  if (replace && directed && disjoint && !return_edge_id)                 \
    return sample<true, true, true, false, false>(__VA_ARGS__);           \
  if (replace && directed && !disjoint && return_edge_id)                 \
    return sample<true, true, false, true, false>(__VA_ARGS__);           \
  if (replace && directed && !disjoint && !return_edge_id)                \
    return sample<true, true, false, false, false>(__VA_ARGS__);          \
  if (replace && !directed && disjoint && return_edge_id)                 \
    return sample<true, false, true, true, false>(__VA_ARGS__);           \
  if (replace && !directed && disjoint && !return_edge_id)                \
    return sample<true, false, true, false, false>(__VA_ARGS__);          \
  if (replace && !directed && !disjoint && return_edge_id)                \
    return sample<true, false, false, true, false>(__VA_ARGS__);          \
  if (replace && !directed && !disjoint && !return_edge_id)               \
    return sample<true, false, false, false, false>(__VA_ARGS__);         \
  if (!replace && directed && disjoint && return_edge_id)                 \
    return sample<false, true, true, true, false>(__VA_ARGS__);           \
  if (!replace && directed && disjoint && !return_edge_id)                \
    return sample<false, true, true, false, false>(__VA_ARGS__);          \
  if (!replace && directed && !disjoint && return_edge_id)                \
    return sample<false, true, false, true, false>(__VA_ARGS__);          \
  if (!replace && directed && !disjoint && !return_edge_id)               \
    return sample<false, true, false, false, false>(__VA_ARGS__);         \
  if (!replace && !directed && disjoint && return_edge_id)                \
    return sample<false, false, true, true, false>(__VA_ARGS__);          \
  if (!replace && !directed && disjoint && !return_edge_id)               \
    return sample<false, false, true, false, false>(__VA_ARGS__);         \
  if (!replace && !directed && !disjoint && return_edge_id)               \
    return sample<false, false, false, true, false>(__VA_ARGS__);         \
  if (!replace && !directed && !disjoint && !return_edge_id)              \
    return sample<false, false, false, false, false>(__VA_ARGS__);

#define DISPATCH_DIST_SAMPLE(replace, directed, disjoint, ...)  \
  if (replace && directed && disjoint)                          \
    return sample<true, true, true, true, true>(__VA_ARGS__);   \
  if (replace && directed && !disjoint)                         \
    return sample<true, true, false, true, true>(__VA_ARGS__);  \
  if (replace && !directed && disjoint)                         \
    return sample<true, false, true, true, true>(__VA_ARGS__);  \
  if (replace && !directed && !disjoint)                        \
    return sample<true, false, false, true, true>(__VA_ARGS__); \
  if (!replace && directed && disjoint)                         \
    return sample<false, true, true, true, true>(__VA_ARGS__);  \
  if (!replace && directed && !disjoint)                        \
    return sample<false, true, false, true, true>(__VA_ARGS__); \
  if (!replace && !directed && disjoint)                        \
    return sample<false, false, true, true, true>(__VA_ARGS__); \
  if (!replace && !directed && !disjoint)                       \
    return sample<false, false, false, true, true>(__VA_ARGS__);

}  // namespace

std::tuple<at::Tensor,
           at::Tensor,
           at::Tensor,
           c10::optional<at::Tensor>,
           std::vector<int64_t>,
           std::vector<int64_t>>
neighbor_sample_kernel(const at::Tensor& rowptr,
                       const at::Tensor& col,
                       const at::Tensor& seed,
                       const std::vector<int64_t>& num_neighbors,
                       const c10::optional<at::Tensor>& node_time,
                       const c10::optional<at::Tensor>& edge_time,
                       const c10::optional<at::Tensor>& seed_time,
                       const c10::optional<at::Tensor>& edge_weight,
                       bool csc,
                       bool replace,
                       bool directed,
                       bool disjoint,
                       std::string temporal_strategy,
                       bool return_edge_id) {
  const auto out = [&] {
    DISPATCH_SAMPLE(replace, directed, disjoint, return_edge_id, rowptr, col,
                    seed, num_neighbors, node_time, edge_time, seed_time,
                    edge_weight, csc, temporal_strategy);
  }();
  return std::make_tuple(std::get<0>(out), std::get<1>(out), std::get<2>(out),
                         std::get<3>(out), std::get<4>(out), std::get<5>(out));
}

std::tuple<c10::Dict<rel_type, at::Tensor>,
           c10::Dict<rel_type, at::Tensor>,
           c10::Dict<node_type, at::Tensor>,
           c10::optional<c10::Dict<rel_type, at::Tensor>>,
           c10::Dict<node_type, std::vector<int64_t>>,
           c10::Dict<rel_type, std::vector<int64_t>>>
hetero_neighbor_sample_kernel(
    const std::vector<node_type>& node_types,
    const std::vector<edge_type>& edge_types,
    const c10::Dict<rel_type, at::Tensor>& rowptr_dict,
    const c10::Dict<rel_type, at::Tensor>& col_dict,
    const c10::Dict<node_type, at::Tensor>& seed_dict,
    const c10::Dict<rel_type, std::vector<int64_t>>& num_neighbors_dict,
    const c10::optional<c10::Dict<node_type, at::Tensor>>& node_time_dict,
    const c10::optional<c10::Dict<rel_type, at::Tensor>>& edge_time_dict,
    const c10::optional<c10::Dict<node_type, at::Tensor>>& seed_time_dict,
    const c10::optional<c10::Dict<rel_type, at::Tensor>>& edge_weight_dict,
    bool csc,
    bool replace,
    bool directed,
    bool disjoint,
    std::string temporal_strategy,
    bool return_edge_id) {
  DISPATCH_SAMPLE(replace, directed, disjoint, return_edge_id, node_types,
                  edge_types, rowptr_dict, col_dict, seed_dict,
                  num_neighbors_dict, node_time_dict, edge_time_dict,
                  seed_time_dict, edge_weight_dict, csc, temporal_strategy);
}

std::tuple<at::Tensor, at::Tensor, std::vector<int64_t>>
dist_neighbor_sample_kernel(const at::Tensor& rowptr,
                            const at::Tensor& col,
                            const at::Tensor& seed,
                            const int64_t num_neighbors,
                            const c10::optional<at::Tensor>& node_time,
                            const c10::optional<at::Tensor>& edge_time,
                            const c10::optional<at::Tensor>& seed_time,
                            const c10::optional<at::Tensor>& edge_weight,
                            bool csc,
                            bool replace,
                            bool directed,
                            bool disjoint,
                            std::string temporal_strategy) {
  const auto out = [&] {
    DISPATCH_DIST_SAMPLE(replace, directed, disjoint, rowptr, col, seed,
                         {num_neighbors}, node_time, edge_time, seed_time,
                         edge_weight, csc, temporal_strategy);
  }();
  return std::make_tuple(std::get<2>(out), std::get<3>(out).value(),
                         std::get<6>(out));
}

TORCH_LIBRARY_IMPL(pyg, CPU, m) {
  m.impl(TORCH_SELECTIVE_NAME("pyg::neighbor_sample"),
         TORCH_FN(neighbor_sample_kernel));
}

// We use `BackendSelect` as a fallback to the dispatcher logic as automatic
// dispatching of dictionaries is not yet supported by PyTorch.
// See: pytorch/aten/src/ATen/templates/RegisterBackendSelect.cpp.
TORCH_LIBRARY_IMPL(pyg, BackendSelect, m) {
  m.impl(TORCH_SELECTIVE_NAME("pyg::hetero_neighbor_sample"),
         TORCH_FN(hetero_neighbor_sample_kernel));
}

TORCH_LIBRARY_IMPL(pyg, CPU, m) {
  m.impl(TORCH_SELECTIVE_NAME("pyg::dist_neighbor_sample"),
         TORCH_FN(dist_neighbor_sample_kernel));
}

}  // namespace sampler
}  // namespace pyg
