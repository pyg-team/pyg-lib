#include "../random_walk_kernel.h"

#include <ATen/Parallel.h>
#include <torch/library.h>

#include "pyg_lib/csrc/random/cpu/rand_engine.h"

namespace pyg {
namespace sampler {

namespace {

template <bool WithEdges>
auto random_walk_kernel(const at::Tensor& rowptr,
                        const at::Tensor& col,
                        const at::Tensor& seed,
                        int64_t walk_length,
                        double p,
                        double q) {
  detail::check_random_walk_inputs(rowptr, col, seed, walk_length, p, q);
  const auto ptr = rowptr.contiguous();
  const auto idx = col.contiguous();
  const auto start = seed.contiguous();
  const auto out = seed.new_empty({seed.numel(), walk_length + 1});
  at::Tensor edges;
  if constexpr (WithEdges)
    edges =
        at::empty({seed.numel(), walk_length}, seed.options().dtype(at::kLong));

  const bool uniform = p == 1 && q == 1;
  // Use PyTorch's RNG to seed independent Philox streams for biased walks.
  const auto key =
      uniform ? 0 : at::empty({}, at::kLong).random_().item<int64_t>();
  AT_DISPATCH_INTEGRAL_TYPES(seed.scalar_type(), "random_walk_kernel", [&] {
    const detail::WalkGraph<scalar_t> graph{ptr.const_data_ptr<scalar_t>(),
                                            idx.const_data_ptr<scalar_t>(),
                                            ptr.numel() - 1,
                                            idx.numel(),
                                            p,
                                            q};
    const auto seed_data = start.const_data_ptr<scalar_t>();
    auto out_data = out.data_ptr<scalar_t>();
    auto edge_data = WithEdges ? edges.data_ptr<int64_t>() : nullptr;
    const auto grain = at::internal::GRAIN_SIZE / (walk_length + 1);
    at::parallel_for(0, seed.numel(), grain, [&](int64_t first, int64_t last) {
      std::optional<pyg::random::RandintEngine<int64_t>> eng;
      if (uniform)
        eng.emplace();
      for (auto i = first; i < last; ++i) {
        at::Philox4_32 rng(key, i);
        int64_t v = seed_data[i], prev = -1;
        out_data[i * (walk_length + 1)] = v;
        for (int64_t j = 0; j < walk_length; ++j) {
          int64_t begin, end, e = -1;
          graph.row(v, begin, end);
          if (begin < end) {
            e = uniform ? (*eng)(begin, end)
                        : graph.sample(begin, end, prev, rng);
            prev = v;
            v = graph.col[e];
          }
          out_data[i * (walk_length + 1) + j + 1] = v;
          if constexpr (WithEdges)
            edge_data[i * walk_length + j] = e;
        }
      }
    });
  });
  if constexpr (WithEdges)
    return std::make_tuple(out, edges);
  else
    return out;
}

}  // namespace

TORCH_LIBRARY_IMPL(pyg, CPU, m) {
  m.impl(TORCH_SELECTIVE_NAME("pyg::random_walk"),
         TORCH_FN(random_walk_kernel<false>));
  m.impl(TORCH_SELECTIVE_NAME("pyg::random_walk_with_edges"),
         TORCH_FN(random_walk_kernel<true>));
}

}  // namespace sampler
}  // namespace pyg
