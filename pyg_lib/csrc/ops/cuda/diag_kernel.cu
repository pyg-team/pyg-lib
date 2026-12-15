// Ported from `rusty1s/pytorch_sparse` (MIT License).

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <algorithm>

namespace pyg {
namespace ops {

namespace {

#define THREADS 1024

__global__ void non_diag_mask_cuda_kernel(const int64_t* row_data,
                                          const int64_t* col_data,
                                          bool* out_data,
                                          int64_t N,
                                          int64_t k,
                                          int64_t num_diag,
                                          int64_t numel) {
  int64_t thread_idx = blockDim.x * blockIdx.x + threadIdx.x;

  if (thread_idx < numel) {
    int64_t r = row_data[thread_idx], c = col_data[thread_idx];

    if (k < 0) {
      if (r + k < 0) {
        out_data[thread_idx] = true;
      } else if (r + k >= N) {
        out_data[thread_idx + num_diag] = true;
      } else if (r + k > c) {
        out_data[thread_idx + r + k] = true;
      } else if (r + k < c) {
        out_data[thread_idx + r + k + 1] = true;
      }
    } else {
      if (r + k >= N) {
        out_data[thread_idx + num_diag] = true;
      } else if (r + k > c) {
        out_data[thread_idx + r] = true;
      } else if (r + k < c) {
        out_data[thread_idx + r + 1] = true;
      }
    }
  }
}

at::Tensor non_diag_mask_kernel_cuda(const at::Tensor& row,
                                     const at::Tensor& col,
                                     int64_t M,
                                     int64_t N,
                                     int64_t k) {
  TORCH_CHECK(row.dim() == 1 && col.dim() == 1 && row.numel() == col.numel(),
              "'row' and 'col' need to be one-dimensional of the same size");
  TORCH_CHECK(row.device() == col.device(),
              "'row' and 'col' must be on the same device");
  const c10::cuda::CUDAGuard device_guard(row.device());

  const auto row_c = row.contiguous();
  const auto col_c = col.contiguous();
  const auto E = row_c.numel();
  const auto num_diag =
      std::max<int64_t>(0, k < 0 ? std::min(M + k, N) : std::min(M, N - k));

  auto mask = at::zeros({E + num_diag}, row.options().dtype(at::kBool));
  if (E == 0)
    return mask;

  const auto stream = at::cuda::getCurrentCUDAStream();
  non_diag_mask_cuda_kernel<<<(E + THREADS - 1) / THREADS, THREADS, 0,
                              stream>>>(
      row_c.const_data_ptr<int64_t>(), col_c.const_data_ptr<int64_t>(),
      mask.data_ptr<bool>(), N, k, num_diag, E);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return mask;
}

}  // namespace

TORCH_LIBRARY_IMPL(pyg, CUDA, m) {
  m.impl(TORCH_SELECTIVE_NAME("pyg::non_diag_mask"),
         TORCH_FN(non_diag_mask_kernel_cuda));
}

}  // namespace ops
}  // namespace pyg
