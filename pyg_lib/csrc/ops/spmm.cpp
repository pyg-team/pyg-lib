#include "spmm.h"

#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/library.h>

namespace pyg {
namespace ops {

PYG_API std::tuple<at::Tensor, at::Tensor> spmm(
    const at::Tensor& rowptr,
    const at::Tensor& col,
    const std::optional<at::Tensor>& value,
    const at::Tensor& mat,
    c10::string_view reduce,
    const std::optional<at::Tensor>& row,
    const std::optional<at::Tensor>& colptr,
    const std::optional<at::Tensor>& csr2csc) {
  at::TensorArg rowptr_arg{rowptr, "rowptr", 0};
  at::TensorArg col_arg{col, "col", 1};
  at::TensorArg mat_arg{mat, "mat", 3};
  at::CheckedFrom c{"spmm"};

  at::checkAllDefined(c, {rowptr_arg, col_arg, mat_arg});
  at::checkScalarType(c, rowptr_arg, at::kLong);
  at::checkScalarType(c, col_arg, at::kLong);

  static auto op = c10::Dispatcher::singleton()
                       .findSchemaOrThrow("pyg::spmm", "")
                       .typed<decltype(spmm)>();
  return op.call(rowptr, col, value, mat, reduce, row, colptr, csr2csc);
}

PYG_API at::Tensor spmm_value_backward(const at::Tensor& row,
                                       const at::Tensor& rowptr,
                                       const at::Tensor& col,
                                       const at::Tensor& mat,
                                       const at::Tensor& grad,
                                       c10::string_view reduce) {
  at::TensorArg row_arg{row, "row", 0};
  at::TensorArg rowptr_arg{rowptr, "rowptr", 1};
  at::TensorArg col_arg{col, "col", 2};
  at::TensorArg mat_arg{mat, "mat", 3};
  at::TensorArg grad_arg{grad, "grad", 4};
  at::CheckedFrom c{"spmm_value_backward"};

  at::checkAllDefined(c, {row_arg, rowptr_arg, col_arg, mat_arg, grad_arg});

  static auto op = c10::Dispatcher::singleton()
                       .findSchemaOrThrow("pyg::spmm_value_backward", "")
                       .typed<decltype(spmm_value_backward)>();
  return op.call(row, rowptr, col, mat, grad, reduce);
}

TORCH_LIBRARY_FRAGMENT(pyg, m) {
  m.def(TORCH_SELECTIVE_SCHEMA(
      "pyg::spmm(Tensor rowptr, Tensor col, Tensor? value, Tensor mat, "
      "str reduce='sum', Tensor? row=None, Tensor? colptr=None, "
      "Tensor? csr2csc=None) -> (Tensor, Tensor)"));
  m.def(TORCH_SELECTIVE_SCHEMA(
      "pyg::spmm_value_backward(Tensor row, Tensor rowptr, Tensor col, "
      "Tensor mat, Tensor grad, str reduce='sum') -> Tensor"));
}

}  // namespace ops
}  // namespace pyg
