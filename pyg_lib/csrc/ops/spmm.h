#pragma once

#include <ATen/ATen.h>
#include <ATen/OpMathType.h>
#include "pyg_lib/csrc/macros.h"

#include <string>
#include <tuple>
#include <type_traits>

#include "pyg_lib/csrc/utils/string.h"

namespace pyg {
namespace ops {

// Performs a sparse-dense matrix multiplication between the CSR matrix
// `(rowptr, col, value)` of shape `[M, N]` and the (batched) dense matrix
// `mat` of shape `[*, N, K]`, reducing all neighbor contributions via `reduce`
// (`"sum"`, `"mean"`, `"min"` or `"max"`).
// Returns the output of shape `[*, M, K]` and, for `"min"` and `"max"`
// reductions, the indices of selected non-zero entries (empty otherwise).
// The optional `row`, `colptr` and `csr2csc` tensors are only used in the
// backward pass, and are computed on-the-fly if not given.
PYG_API std::tuple<at::Tensor, at::Tensor> spmm(
    const at::Tensor& rowptr,
    const at::Tensor& col,
    const std::optional<at::Tensor>& value,
    const at::Tensor& mat,
    reduction_string_t reduce,
    const std::optional<at::Tensor>& row,
    const std::optional<at::Tensor>& colptr,
    const std::optional<at::Tensor>& csr2csc);

// Computes the gradient of `spmm` with respect to its non-zero values for
// `"sum"` and `"mean"` reductions.
PYG_API at::Tensor spmm_value_backward(const at::Tensor& row,
                                       const at::Tensor& rowptr,
                                       const at::Tensor& col,
                                       const at::Tensor& mat,
                                       const at::Tensor& grad,
                                       reduction_string_t reduce);

namespace detail {

// A row length and an intermediate sum need not fit in the output dtype.
template <typename T>
using spmm_acc_t =
    std::conditional_t<std::is_integral_v<T>, int64_t, at::opmath_type<T>>;

void check_spmm_inputs(const at::Tensor& rowptr,
                       const at::Tensor& col,
                       const std::optional<at::Tensor>& value,
                       const at::Tensor& mat,
                       const std::optional<at::Tensor>& row,
                       const std::optional<at::Tensor>& colptr,
                       const std::optional<at::Tensor>& csr2csc,
                       const at::Tensor& grad = {});

}  // namespace detail
}  // namespace ops
}  // namespace pyg
