#include "../random_walk_kernel.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

namespace pyg {
namespace sampler {

namespace {

template <typename scalar_t, bool Uniform>
__global__ void random_walk_kernel_impl(detail::WalkGraph<scalar_t> graph,
                                        const scalar_t* __restrict__ seed_data,
                                        const float* __restrict__ rand_data,
                                        const int64_t* __restrict__ key,
                                        scalar_t* __restrict__ out_data,
                                        int64_t* __restrict__ edge_data,
                                        int64_t num_seeds,
                                        int64_t walk_length) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < num_seeds;
       i += blockDim.x * gridDim.x) {
    at::Philox4_32 rng(Uniform ? 0 : *key, i);
    int64_t v = seed_data[i], prev = -1;
    out_data[i] = v;
    for (int64_t j = 0; j < walk_length; ++j) {
      int64_t begin, end, e = -1;
      graph.row(v, begin, end);
      if (begin < end) {
        if constexpr (Uniform) {
          const double u = rand_data[j * num_seeds + i];
          e = begin + static_cast<int64_t>(u * (end - begin));
        } else {
          e = graph.sample(begin, end, prev, rng);
        }
        prev = v;
        v = graph.col[e];
      }
      out_data[(j + 1) * num_seeds + i] = v;
      if (edge_data)
        edge_data[j * num_seeds + i] = e;
    }
  }
}

template <bool WithEdges>
auto random_walk_kernel(const at::Tensor& rowptr,
                        const at::Tensor& col,
                        const at::Tensor& seed,
                        int64_t walk_length,
                        double p,
                        double q) {
  detail::check_random_walk_inputs(rowptr, col, seed, walk_length, p, q);
  const c10::cuda::CUDAGuard device_guard(seed.device());
  const auto ptr = rowptr.contiguous();
  const auto idx = col.contiguous();
  const auto start = seed.contiguous();
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto n = seed.numel();

  // Adjacent threads write adjacent walks at every step.
  const auto out = seed.new_empty({walk_length + 1, n});
  at::Tensor edges;
  if constexpr (WithEdges)
    edges = at::empty({walk_length, n}, seed.options().dtype(at::kLong));

  AT_DISPATCH_INTEGRAL_TYPES(seed.scalar_type(), "random_walk_kernel", [&] {
    if (n == 0)
      return;
    const detail::WalkGraph<scalar_t> graph{ptr.const_data_ptr<scalar_t>(),
                                            idx.const_data_ptr<scalar_t>(),
                                            ptr.numel() - 1,
                                            idx.numel(),
                                            p,
                                            q};
    const auto seed_data = start.const_data_ptr<scalar_t>();
    auto out_data = out.data_ptr<scalar_t>();
    auto edge_data = WithEdges ? edges.data_ptr<int64_t>() : nullptr;
    constexpr int threads = 256;
    const auto blocks = std::min<int64_t>((n + threads - 1) / threads, 65535);
    if (p == 1 && q == 1) {
      auto rand = at::rand({walk_length, n}, seed.options().dtype(at::kFloat));
      random_walk_kernel_impl<scalar_t, true><<<blocks, threads, 0, stream>>>(
          graph, seed_data, rand.const_data_ptr<float>(), nullptr, out_data,
          edge_data, n, walk_length);
    } else {
      // Each walk consumes a variable number of samples from its own stream.
      auto key = at::empty({}, seed.options().dtype(at::kLong)).random_();
      random_walk_kernel_impl<scalar_t, false><<<blocks, threads, 0, stream>>>(
          graph, seed_data, nullptr, key.const_data_ptr<int64_t>(), out_data,
          edge_data, n, walk_length);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
  if constexpr (WithEdges)
    return std::make_tuple(out.t().contiguous(), edges.t().contiguous());
  else
    return out.t().contiguous();
}

}  // namespace

TORCH_LIBRARY_IMPL(pyg, CUDA, m) {
  m.impl(TORCH_SELECTIVE_NAME("pyg::random_walk"),
         TORCH_FN(random_walk_kernel<false>));
  m.impl(TORCH_SELECTIVE_NAME("pyg::random_walk_with_edges"),
         TORCH_FN(random_walk_kernel<true>));
}

}  // namespace sampler
}  // namespace pyg
