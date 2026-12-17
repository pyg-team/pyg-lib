#include "spmm.h"

#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/library.h>

namespace pyg {
namespace ops {

void detail::check_spmm_inputs(const at::Tensor& rowptr,
                               const at::Tensor& col,
                               const std::optional<at::Tensor>& value,
                               const at::Tensor& mat,
                               const std::optional<at::Tensor>& row,
                               const std::optional<at::Tensor>& colptr,
                               const std::optional<at::Tensor>& csr2csc,
                               const at::Tensor& grad) {
  TORCH_CHECK(mat.dim() >= 2, "'mat' needs to be at least two-dimensional");
  const auto check_index = [&](const at::Tensor& index, const char* name,
                               int64_t size = -1) {
    TORCH_CHECK(index.device() == mat.device(), "'", name,
                "' and 'mat' need to be on the same device");
    TORCH_CHECK(index.scalar_type() == at::kLong, "'", name, "' must be int64");
    TORCH_CHECK(index.dim() == 1, "'", name, "' must be one-dimensional");
    TORCH_CHECK(size < 0 || index.numel() == size, "'", name, "' must have ",
                size, " entries");
  };
  TORCH_CHECK(rowptr.numel() >= 1, "'rowptr' must be non-empty");
  check_index(rowptr, "rowptr");
  check_index(col, "col");
  TORCH_CHECK(col.numel() == 0 || (rowptr.numel() > 1 && mat.size(-2) > 0),
              "Non-empty 'col' requires a non-empty sparse matrix");
  if (value.has_value()) {
    TORCH_CHECK(value->device() == mat.device(),
                "'value' and 'mat' need to be on the same device");
    TORCH_CHECK(value->dim() == 1 && value->size(0) == col.size(0),
                "'value' needs to be one-dimensional and match 'col'");
    TORCH_CHECK(value->scalar_type() == mat.scalar_type(),
                "'value' and 'mat' need to have the same data type");
  }
  if (row.has_value())
    check_index(*row, "row", col.numel());
  if (colptr.has_value())
    check_index(*colptr, "colptr", mat.size(-2) + 1);
  if (csr2csc.has_value())
    check_index(*csr2csc, "csr2csc", col.numel());
  if (grad.defined()) {
    auto sizes = mat.sizes().vec();
    sizes[mat.dim() - 2] = rowptr.numel() - 1;
    TORCH_CHECK(grad.device() == mat.device(),
                "'grad' and 'mat' need to be on the same device");
    TORCH_CHECK(
        grad.sizes() == sizes && grad.scalar_type() == mat.scalar_type(),
        "'grad' must match the shape and dtype of the SpMM output");
  }
}

PYG_API std::tuple<at::Tensor, at::Tensor> spmm(
    const at::Tensor& rowptr,
    const at::Tensor& col,
    const std::optional<at::Tensor>& value,
    const at::Tensor& mat,
    reduction_string_t reduce,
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
                                       reduction_string_t reduce) {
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
