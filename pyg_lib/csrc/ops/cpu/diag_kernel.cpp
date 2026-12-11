#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>

#include <algorithm>

namespace pyg {
namespace ops {

namespace {

at::Tensor non_diag_mask_kernel(const at::Tensor& row,
                                const at::Tensor& col,
                                int64_t M,
                                int64_t N,
                                int64_t k) {
  TORCH_CHECK(row.dim() == 1 && col.dim() == 1 && row.numel() == col.numel(),
              "'row' and 'col' need to be one-dimensional of the same size");

  const auto row_c = row.contiguous();
  const auto col_c = col.contiguous();
  const auto E = row_c.numel();
  const auto num_diag =
      std::max<int64_t>(0, k < 0 ? std::min(M + k, N) : std::min(M, N - k));

  auto mask = at::zeros({E + num_diag}, row.options().dtype(at::kBool));
  if (E == 0)
    return mask;

  const auto row_data = row_c.const_data_ptr<int64_t>();
  const auto col_data = col_c.const_data_ptr<int64_t>();
  auto mask_data = mask.data_ptr<bool>();

  // Every entry maps to a distinct output position (given that the input is
  // sorted by row and does not contain diagonal entries):
  at::parallel_for(0, E, at::internal::GRAIN_SIZE,
                   [&](int64_t begin, int64_t end) {
                     for (int64_t i = begin; i < end; ++i) {
                       const auto r = row_data[i], c = col_data[i];
                       if (k < 0) {
                         if (r + k < 0)
                           mask_data[i] = true;
                         else if (r + k >= N)
                           mask_data[i + num_diag] = true;
                         else if (r + k > c)
                           mask_data[i + r + k] = true;
                         else if (r + k < c)
                           mask_data[i + r + k + 1] = true;
                       } else {
                         if (r + k >= N)
                           mask_data[i + num_diag] = true;
                         else if (r + k > c)
                           mask_data[i + r] = true;
                         else if (r + k < c)
                           mask_data[i + r + 1] = true;
                       }
                     }
                   });

  return mask;
}

}  // namespace

TORCH_LIBRARY_IMPL(pyg, CPU, m) {
  m.impl(TORCH_SELECTIVE_NAME("pyg::non_diag_mask"),
         TORCH_FN(non_diag_mask_kernel));
}

}  // namespace ops
}  // namespace pyg
