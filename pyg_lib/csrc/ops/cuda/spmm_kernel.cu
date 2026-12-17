// Ported from `rusty1s/pytorch_sparse` (MIT License).

#include "../spmm.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>
#include <ATen/cuda/detail/IndexUtils.cuh>

#include "pyg_lib/csrc/ops/cuda/reducer.cuh"

namespace pyg {
namespace ops {

namespace {

#define THREADS 256

int64_t batch_size(const at::Tensor& mat) {
  int64_t B = 1;
  for (int64_t i = 0; i < mat.dim() - 2; ++i)
    B *= mat.size(i);
  return B;
}

// Paper: Design Principles for Sparse Matrix Multiplication on the GPU
// Code:  https://github.com/owensgroup/merge-spmm
template <typename scalar_t, ReductionType REDUCE, bool HAS_VALUE>
__global__ void spmm_kernel(const int64_t* rowptr_data,
                            const int64_t* col_data,
                            const scalar_t* value_data,
                            const scalar_t* mat_data,
                            scalar_t* out_data,
                            int64_t* arg_out_data,
                            int B,
                            int M,
                            int N,
                            int K,
                            int64_t E) {
  // We ignore `blockIdx.y` here, because threads across `blockIdx.y` are
  // treated equally.
  int thread_idx = blockDim.x * blockIdx.x + threadIdx.x;

  int row = thread_idx >> 5;             // thread_idx / 32
  int lane_idx = thread_idx & (32 - 1);  // thread_idx % 32
  int batch_idx = row / M;

  // Compute the column index of `mat` in which the thread is operating.
  int mat_col_idx = lane_idx + (blockIdx.y << 5);

  // Helper arrays for warp communication.
  int mat_row, mat_rows[32];
  scalar_t val, vals[HAS_VALUE ? 32 : 1];

  // Do not aggregate/write across the Y-axis (lane_idx < leftover).
  int leftover = K - (blockIdx.y << 5);

  if (batch_idx < B) {
    using opmath_t = detail::spmm_acc_t<scalar_t>;
    const int m = row % M;
    const int64_t row_start = __ldg(rowptr_data + m);
    const int64_t row_end = __ldg(rowptr_data + m + 1);
    CUDA_KERNEL_ASSERT(row_start >= 0 && row_start <= row_end && row_end <= E);
    CUDA_KERNEL_ASSERT((m > 0 || row_start == 0) &&
                       (m < M - 1 || row_end == E));
    int64_t col_idx = row_start + lane_idx;

    opmath_t result = CUDAReducer<opmath_t, REDUCE>::init();
    int64_t arg = E;

    // Iterate over all `col` indices in parallel within a warp.
    for (int64_t c = row_start; c < row_end; c += 32) {
      if (col_idx < row_end) {
        // Coalesced memory access into `col` and `val`.
        const auto column = __ldg(col_data + col_idx);
        CUDA_KERNEL_ASSERT(column >= 0 && column < N);
        mat_row = column * K;
        if (HAS_VALUE)
          val = value_data[col_idx];
      } else {
        mat_row = -1;
        if (HAS_VALUE)
          val = static_cast<scalar_t>(0);
      }
      col_idx += 32;

#pragma unroll
      for (int i = 0; i < 32; i++) {
        // Communication between all threads in a warp.
        mat_rows[i] = shfl_sync(PYG_FULL_MASK, mat_row, i);
        if (HAS_VALUE)
          vals[i] = shfl_sync(PYG_FULL_MASK, val, i);
      }

#pragma unroll
      for (int i = 0; i < 32; i++) {
        if (lane_idx < leftover && mat_rows[i] != -1) {
          // Coalesced memory access into `mat`.
          auto msg = static_cast<opmath_t>(
              mat_data[batch_idx * N * K + mat_rows[i] + mat_col_idx]);
          if (HAS_VALUE)
            msg *= static_cast<opmath_t>(vals[i]);
          if ((REDUCE == ReductionType::MIN || REDUCE == ReductionType::MAX) &&
              (c + i == row_start || msg != msg)) {
            result = msg;
            arg = c + i;
          } else {
            CUDAReducer<opmath_t, REDUCE>::update(&result, msg, &arg, c + i);
          }
        }
      }
    }

    if (lane_idx < leftover) {
      // Coalesced write into `out`.
      const int out_idx = row * K + mat_col_idx;
      CUDAReducer<opmath_t, REDUCE>::write(&result, result, &arg, arg,
                                           row_end - row_start);
      out_data[out_idx] = static_cast<scalar_t>(result);
      if (arg_out_data != nullptr)
        arg_out_data[out_idx] = arg;
    }
  }
}

std::tuple<at::Tensor, at::Tensor> spmm_kernel_cuda(
    const at::Tensor& rowptr,
    const at::Tensor& col,
    const std::optional<at::Tensor>& value,
    const at::Tensor& mat,
    reduction_string_t reduce_str,
    const std::optional<at::Tensor>& row,
    const std::optional<at::Tensor>& colptr,
    const std::optional<at::Tensor>& csr2csc) {
  const auto reduce = to_reduction_type(reduce_str);
  TORCH_CHECK(reduce == ReductionType::SUM || reduce == ReductionType::MEAN ||
                  reduce == ReductionType::MIN || reduce == ReductionType::MAX,
              "spmm does not support reduction '", std::string(reduce_str),
              "'");
  detail::check_spmm_inputs(rowptr, col, value, mat, row, colptr, csr2csc);
  const c10::cuda::CUDAGuard device_guard(mat.device());

  const auto rowptr_c = rowptr.contiguous();
  const auto col_c = col.contiguous();
  const auto mat_c = mat.contiguous();

  const auto M = rowptr_c.numel() - 1;
  const auto N = mat_c.size(-2);
  const auto K = mat_c.size(-1);
  const auto B = batch_size(mat_c);
  const auto E = col_c.numel();

  auto sizes = mat_c.sizes().vec();
  sizes[mat_c.dim() - 2] = M;
  auto out = at::empty(sizes, mat_c.options());

  auto arg_out = has_arg(reduce) ? at::full(out.sizes(), E, rowptr.options())
                                 : at::empty({0}, rowptr.options());

  if (out.numel() == 0)
    return std::make_tuple(out, arg_out);
  if (E == 0 || N == 0) {
    out.fill_(0);
    return std::make_tuple(out, arg_out);
  }
  TORCH_CHECK(at::cuda::detail::canUse32BitIndexMath(mat_c) &&
                  at::cuda::detail::canUse32BitIndexMath(out) &&
                  32 * B * M < std::numeric_limits<int>::max(),
              "'spmm' inputs are too large for 32-bit indexing");

  std::optional<at::Tensor> value_c;
  if (value.has_value())
    value_c = value->contiguous();

  int64_t* arg_out_data =
      has_arg(reduce) ? arg_out.data_ptr<int64_t>() : nullptr;
  TORCH_CHECK((K + 31) / 32 <= 65535,
              "'spmm' feature dimension exceeds the CUDA grid limit");
  const auto blocks = dim3((32 * B * M + THREADS - 1) / THREADS, (K + 31) / 32);
  const auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_ALL_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16, mat_c.scalar_type(),
      "spmm_kernel_cuda", [&] {
        const auto rowptr_data = rowptr_c.const_data_ptr<int64_t>();
        const auto col_data = col_c.const_data_ptr<int64_t>();
        const auto mat_data = mat_c.const_data_ptr<scalar_t>();
        auto out_data = out.data_ptr<scalar_t>();

        PYG_DISPATCH_SEGMENT_REDUCTION_TYPES(reduce, [&] {
          if (value_c.has_value()) {
            spmm_kernel<scalar_t, REDUCE, true><<<blocks, THREADS, 0, stream>>>(
                rowptr_data, col_data, value_c->const_data_ptr<scalar_t>(),
                mat_data, out_data, arg_out_data, B, M, N, K, E);
          } else {
            spmm_kernel<scalar_t, REDUCE, false>
                <<<blocks, THREADS, 0, stream>>>(rowptr_data, col_data, nullptr,
                                                 mat_data, out_data,
                                                 arg_out_data, B, M, N, K, E);
          }
          C10_CUDA_KERNEL_LAUNCH_CHECK();
        });
      });

  return std::make_tuple(out, arg_out);
}

template <typename scalar_t, ReductionType REDUCE>
__global__ void spmm_value_backward_kernel(const int64_t* row_data,
                                           const int64_t* rowptr_data,
                                           const int64_t* col_data,
                                           const scalar_t* mat_data,
                                           const scalar_t* grad_data,
                                           scalar_t* out_data,
                                           int B,
                                           int M,
                                           int N,
                                           int E,
                                           int K) {
  int thread_idx = blockDim.x * blockIdx.x + threadIdx.x;

  int index_idx = (thread_idx >> 5);     // thread_idx / 32
  int lane_idx = thread_idx & (32 - 1);  // thread_idx % 32

  if (index_idx < E) {
    using opmath_t = detail::spmm_acc_t<scalar_t>;
    const int64_t row = __ldg(row_data + index_idx);
    const int64_t col = __ldg(col_data + index_idx);
    CUDA_KERNEL_ASSERT(row >= 0 && row < M && col >= 0 && col < N);
    const auto row_start = __ldg(rowptr_data + row);
    const auto row_end = __ldg(rowptr_data + row + 1);
    CUDA_KERNEL_ASSERT(row_start >= 0 && row_start <= index_idx &&
                       index_idx < row_end && row_end <= E);

    opmath_t val = 0;
    for (int b = 0; b < B; b++) {
      for (int64_t k = lane_idx; k < K; k += 32) {
        val += static_cast<opmath_t>(mat_data[b * N * K + col * K + k]) *
               static_cast<opmath_t>(grad_data[b * M * K + row * K + k]);
      }
    }

#pragma unroll
    for (int i = 32 / 2; i > 0; i /= 2) {  // Parallel reduction inside a warp.
      val += shfl_down_sync(PYG_FULL_MASK, val, i);
    }

    if (lane_idx == 0) {
      if (REDUCE == ReductionType::MEAN)
        val /= static_cast<opmath_t>(row_end - row_start);
      out_data[index_idx] = static_cast<scalar_t>(val);
    }
  }
}

at::Tensor spmm_value_backward_kernel_cuda(const at::Tensor& row,
                                           const at::Tensor& rowptr,
                                           const at::Tensor& col,
                                           const at::Tensor& mat,
                                           const at::Tensor& grad,
                                           reduction_string_t reduce_str) {
  const auto reduce = to_reduction_type(reduce_str);
  TORCH_CHECK(reduce == ReductionType::SUM || reduce == ReductionType::MEAN,
              "spmm_value_backward only supports 'sum' and 'mean' reductions");
  detail::check_spmm_inputs(rowptr, col, std::nullopt, mat, row, std::nullopt,
                            std::nullopt, grad);
  const c10::cuda::CUDAGuard device_guard(mat.device());

  const auto row_c = row.contiguous();
  const auto rowptr_c = rowptr.contiguous();
  const auto col_c = col.contiguous();
  const auto mat_c = mat.contiguous();
  const auto grad_c = grad.contiguous();

  const auto M = grad_c.size(-2);
  const auto N = mat_c.size(-2);
  const auto E = row_c.numel();
  const auto K = mat_c.size(-1);
  const auto B = batch_size(mat_c);

  auto out = at::zeros({E}, grad_c.options());
  if (E == 0 || K == 0 || B == 0)
    return out;
  TORCH_CHECK(at::cuda::detail::canUse32BitIndexMath(mat_c) &&
                  at::cuda::detail::canUse32BitIndexMath(grad_c) &&
                  32 * E < std::numeric_limits<int>::max(),
              "'spmm' inputs are too large for 32-bit indexing");

  const auto blocks = dim3((E * 32 + THREADS - 1) / THREADS);
  const auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_ALL_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16, mat_c.scalar_type(),
      "spmm_value_backward_kernel_cuda", [&] {
        const auto mat_data = mat_c.const_data_ptr<scalar_t>();
        const auto grad_data = grad_c.const_data_ptr<scalar_t>();
        auto out_data = out.data_ptr<scalar_t>();

        if (reduce == ReductionType::SUM) {
          spmm_value_backward_kernel<scalar_t, ReductionType::SUM>
              <<<blocks, THREADS, 0, stream>>>(
                  row_c.const_data_ptr<int64_t>(),
                  rowptr_c.const_data_ptr<int64_t>(),
                  col_c.const_data_ptr<int64_t>(), mat_data, grad_data,
                  out_data, B, M, N, E, K);
        } else {
          spmm_value_backward_kernel<scalar_t, ReductionType::MEAN>
              <<<blocks, THREADS, 0, stream>>>(
                  row_c.const_data_ptr<int64_t>(),
                  rowptr_c.const_data_ptr<int64_t>(),
                  col_c.const_data_ptr<int64_t>(), mat_data, grad_data,
                  out_data, B, M, N, E, K);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      });

  return out;
}

}  // namespace

TORCH_LIBRARY_IMPL(pyg, CUDA, m) {
  m.impl(TORCH_SELECTIVE_NAME("pyg::spmm"), TORCH_FN(spmm_kernel_cuda));
  m.impl(TORCH_SELECTIVE_NAME("pyg::spmm_value_backward"),
         TORCH_FN(spmm_value_backward_kernel_cuda));
}

}  // namespace ops
}  // namespace pyg
