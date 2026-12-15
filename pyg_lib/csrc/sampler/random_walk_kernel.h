// Node2Vec sampling adapted from rusty1s/pytorch_cluster (MIT License).
#pragma once

#include <ATen/ATen.h>
#include <ATen/core/PhiloxRNGEngine.h>
#include <cmath>

namespace pyg {
namespace sampler {
namespace detail {

inline void check_random_walk_inputs(const at::Tensor& rowptr,
                                     const at::Tensor& col,
                                     const at::Tensor& seed,
                                     int64_t length,
                                     double p,
                                     double q) {
  TORCH_CHECK(
      rowptr.device() == col.device() && rowptr.device() == seed.device(),
      "rowptr, col and seed must be on the same device");
  TORCH_CHECK(rowptr.scalar_type() == col.scalar_type() &&
                  rowptr.scalar_type() == seed.scalar_type(),
              "rowptr, col and seed must have the same dtype");
  TORCH_CHECK(rowptr.dim() == 1 && col.dim() == 1 && seed.dim() == 1 &&
                  rowptr.numel() >= 1,
              "Expected 1-D rowptr, col and seed and non-empty rowptr");
  TORCH_CHECK(length >= 0 && length < INT64_MAX, "Invalid walk_length");
  TORCH_CHECK(p > 0 && q > 0 && std::isfinite(p) && std::isfinite(q),
              "p and q must be finite and positive");
}

template <typename scalar_t>
struct WalkGraph {
  const scalar_t* rowptr;
  const scalar_t* col;
  int64_t num_nodes, num_edges;
  double p, q;

  C10_HOST_DEVICE void row(int64_t v, int64_t& begin, int64_t& end) const {
#ifdef __CUDA_ARCH__
    CUDA_KERNEL_ASSERT(v >= 0 && v < num_nodes);
#else
    TORCH_CHECK(v >= 0 && v < num_nodes, "Node index out of bounds");
#endif
    begin = rowptr[v];
    end = rowptr[v + 1];
#ifdef __CUDA_ARCH__
    CUDA_KERNEL_ASSERT(begin >= 0 && begin <= end && end <= num_edges);
#else
    TORCH_CHECK(begin >= 0 && begin <= end && end <= num_edges,
                "Invalid rowptr range");
#endif
  }

  // The transition weight is the reciprocal of this divisor. As in
  // torch-cluster, a directed neighbor has an edge back to the previous node.
  C10_HOST_DEVICE double divisor(int64_t prev, int64_t candidate) const {
    if (candidate == prev)
      return p;
    if (q == 1)
      return 1;
    int64_t begin, end;
    row(candidate, begin, end);
    for (auto e = begin; e < end; ++e)
      if (col[e] == prev)
        return 1;
    return q;
  }

  C10_HOST_DEVICE int64_t sample(int64_t begin,
                                 int64_t end,
                                 int64_t prev,
                                 at::Philox4_32& rng) const {
    if (end - begin == 1)
      return begin;
    constexpr double unit = 1.0 / 4294967296.0;  // Philox yields uint32_t.
    const double scale = fmin(1., fmin(p, q));
    for (int attempt = 0; attempt < 32; ++attempt) {
      const auto e = begin + static_cast<int64_t>(rng() * unit * (end - begin));
      if (prev < 0 || rng() * unit < scale / divisor(prev, col[e]))
        return e;
    }

    // When the highest-weight category is absent, rejection sampling can
    // take arbitrarily long. Finish with an exact weighted reservoir draw.
    int64_t chosen = begin;
    double total = 0, minimum = INFINITY;
    for (auto e = begin; e < end; ++e) {
      const double d = divisor(prev, col[e]);
      if (d < minimum) {
        total *= d / minimum;
        minimum = d;
      }
      const double weight = minimum / d;
      total += weight;
      if (rng() * unit * total < weight)
        chosen = e;
    }
    return chosen;
  }
};

}  // namespace detail
}  // namespace sampler
}  // namespace pyg
