#include "diag.h"

#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/library.h>

namespace pyg {
namespace ops {

PYG_API at::Tensor non_diag_mask(const at::Tensor& row,
                                 const at::Tensor& col,
                                 int64_t M,
                                 int64_t N,
                                 int64_t k) {
  at::TensorArg row_arg{row, "row", 0};
  at::TensorArg col_arg{col, "col", 1};
  at::CheckedFrom c{"non_diag_mask"};

  at::checkAllDefined(c, {row_arg, col_arg});
  at::checkDim(c, row_arg, 1);
  at::checkDim(c, col_arg, 1);
  at::checkSameSize(c, row_arg, col_arg);
  at::checkScalarType(c, row_arg, at::kLong);
  at::checkScalarType(c, col_arg, at::kLong);

  static auto op = c10::Dispatcher::singleton()
                       .findSchemaOrThrow("pyg::non_diag_mask", "")
                       .typed<decltype(non_diag_mask)>();
  return op.call(row, col, M, N, k);
}

TORCH_LIBRARY_FRAGMENT(pyg, m) {
  m.def(TORCH_SELECTIVE_SCHEMA(
      "pyg::non_diag_mask(Tensor row, Tensor col, int M, int N, int k=0) "
      "-> Tensor"));
}

}  // namespace ops
}  // namespace pyg
