#pragma once

#include <ATen/ATen.h>
#include "pyg_lib/csrc/macros.h"

namespace pyg {
namespace ops {

// Given the (row-sorted and diagonal-free) non-zero indices `(row, col)` of a
// sparse matrix of shape `[M, N]`, computes a mask of size
// `row.numel() + num_diag` that indicates which positions of the output hold
// the original non-zero entries after inserting the `k`-th diagonal.
PYG_API at::Tensor non_diag_mask(const at::Tensor& row,
                                 const at::Tensor& col,
                                 int64_t M,
                                 int64_t N,
                                 int64_t k);

}  // namespace ops
}  // namespace pyg
