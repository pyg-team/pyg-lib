#include "../spmm.h"

#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>

#include <algorithm>
#include <vector>

#include "pyg_lib/csrc/ops/cpu/reducer.h"

namespace pyg {
namespace ops {

namespace {

int64_t batch_size(const at::Tensor& mat) {
  int64_t B = 1;
  for (int64_t i = 0; i < mat.dim() - 2; ++i)
    B *= mat.size(i);
  return B;
}

template <typename scalar_t, ReductionType REDUCE, bool HAS_VALUE>
void spmm_impl(const int64_t* rowptr_data,
               const int64_t* col_data,
               const scalar_t* value_data,
               const scalar_t* mat_data,
               scalar_t* out_data,
               int64_t* arg_out_data,
               int64_t B,
               int64_t M,
               int64_t N,
               int64_t K,
               int64_t E) {
  using opmath_t = detail::spmm_acc_t<scalar_t>;

  const int64_t grain_size = std::max<int64_t>(
      1, at::internal::GRAIN_SIZE /
             (std::max<int64_t>(K, 1) * std::max<int64_t>(E / M, 1)));

  at::parallel_for(0, B * M, grain_size, [&](int64_t begin, int64_t end) {
    std::vector<opmath_t> vals(K);
    std::vector<int64_t> args(K);

    for (int64_t i = begin; i < end; ++i) {
      const auto b = i / M, m = i % M;
      const auto row_start = rowptr_data[m], row_end = rowptr_data[m + 1];
      TORCH_CHECK(row_start >= 0 && row_start <= row_end && row_end <= E,
                  "Invalid CSR row range");

      for (int64_t k = 0; k < K; ++k) {
        vals[k] = Reducer<opmath_t, REDUCE>::init();
        args[k] = E;
      }

      auto offset = b * N * K;
      for (auto e = row_start; e < row_end; ++e) {
        const auto c = col_data[e];
        TORCH_CHECK(c >= 0 && c < N, "'col' index out of bounds");
        const opmath_t val =
            HAS_VALUE ? static_cast<opmath_t>(value_data[e]) : opmath_t(1);
        for (int64_t k = 0; k < K; ++k) {
          auto mat_val = static_cast<opmath_t>(mat_data[offset + c * K + k]);
          if (HAS_VALUE)
            mat_val *= val;
          // The first edge wins even for +/-inf and dtype extrema.
          if ((REDUCE == ReductionType::MIN || REDUCE == ReductionType::MAX) &&
              (e == row_start || mat_val != mat_val)) {
            vals[k] = mat_val;
            args[k] = e;
          } else {
            Reducer<opmath_t, REDUCE>::update(&vals[k], mat_val, &args[k], e);
          }
        }
      }

      offset = b * M * K + m * K;
      for (int64_t k = 0; k < K; ++k) {
        Reducer<opmath_t, REDUCE>::write(&vals[k], vals[k], &args[k], args[k],
                                         row_end - row_start);
        out_data[offset + k] = static_cast<scalar_t>(vals[k]);
        if (arg_out_data != nullptr)
          arg_out_data[offset + k] = args[k];
      }
    }
  });
}

std::tuple<at::Tensor, at::Tensor> spmm_kernel(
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

  const auto rowptr_c = rowptr.contiguous();
  const auto col_c = col.contiguous();
  const auto mat_c = mat.contiguous();

  const auto M = rowptr_c.numel() - 1;
  const auto N = mat_c.size(-2);
  const auto K = mat_c.size(-1);
  const auto B = batch_size(mat_c);
  const auto E = col_c.numel();

  const auto rowptr_data = rowptr_c.const_data_ptr<int64_t>();
  TORCH_CHECK(rowptr_data[0] == 0 && rowptr_data[M] == E,
              "'rowptr' must start at zero and end at the number of edges");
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

  std::optional<at::Tensor> value_c;
  if (value.has_value())
    value_c = value->contiguous();

  int64_t* arg_out_data =
      has_arg(reduce) ? arg_out.data_ptr<int64_t>() : nullptr;

  AT_DISPATCH_ALL_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16, mat_c.scalar_type(),
      "spmm_kernel", [&] {
        const auto col_data = col_c.const_data_ptr<int64_t>();
        const auto mat_data = mat_c.const_data_ptr<scalar_t>();
        auto out_data = out.data_ptr<scalar_t>();

        PYG_DISPATCH_SEGMENT_REDUCTION_TYPES(reduce, [&] {
          if (value_c.has_value()) {
            spmm_impl<scalar_t, REDUCE, true>(
                rowptr_data, col_data, value_c->const_data_ptr<scalar_t>(),
                mat_data, out_data, arg_out_data, B, M, N, K, E);
          } else {
            spmm_impl<scalar_t, REDUCE, false>(rowptr_data, col_data, nullptr,
                                               mat_data, out_data, arg_out_data,
                                               B, M, N, K, E);
          }
        });
      });

  return std::make_tuple(out, arg_out);
}

at::Tensor spmm_value_backward_kernel(const at::Tensor& row,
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

  AT_DISPATCH_ALL_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16, mat_c.scalar_type(),
      "spmm_value_backward_kernel", [&] {
        using opmath_t = detail::spmm_acc_t<scalar_t>;
        const auto row_data = row_c.const_data_ptr<int64_t>();
        const auto rowptr_data = rowptr_c.const_data_ptr<int64_t>();
        const auto col_data = col_c.const_data_ptr<int64_t>();
        const auto mat_data = mat_c.const_data_ptr<scalar_t>();
        const auto grad_data = grad_c.const_data_ptr<scalar_t>();
        auto out_data = out.data_ptr<scalar_t>();

        const int64_t grain_size = std::max<int64_t>(
            1, at::internal::GRAIN_SIZE / std::max<int64_t>(B * K, 1));
        at::parallel_for(0, E, grain_size, [&](int64_t begin, int64_t end) {
          for (int64_t e = begin; e < end; ++e) {
            const auto r = row_data[e], c = col_data[e];
            TORCH_CHECK(r >= 0 && r < M && rowptr_data[r] <= e &&
                            e < rowptr_data[r + 1],
                        "'row' does not match 'rowptr'");
            TORCH_CHECK(c >= 0 && c < N, "'col' index out of bounds");
            opmath_t val = 0;
            for (int64_t b = 0; b < B; ++b) {
              for (int64_t k = 0; k < K; ++k) {
                val += static_cast<opmath_t>(mat_data[b * N * K + c * K + k]) *
                       static_cast<opmath_t>(grad_data[b * M * K + r * K + k]);
              }
            }
            if (reduce == ReductionType::MEAN) {
              const auto count = rowptr_data[r + 1] - rowptr_data[r];
              val /= static_cast<opmath_t>(std::max<int64_t>(count, 1));
            }
            out_data[e] = static_cast<scalar_t>(val);
          }
        });
      });

  return out;
}

}  // namespace

TORCH_LIBRARY_IMPL(pyg, CPU, m) {
  m.impl(TORCH_SELECTIVE_NAME("pyg::spmm"), TORCH_FN(spmm_kernel));
  m.impl(TORCH_SELECTIVE_NAME("pyg::spmm_value_backward"),
         TORCH_FN(spmm_value_backward_kernel));
}

}  // namespace ops
}  // namespace pyg
