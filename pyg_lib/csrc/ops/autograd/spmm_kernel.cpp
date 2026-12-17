#include "../spmm.h"

#include <torch/autograd.h>

#include <string>

#include "pyg_lib/csrc/utils/reduction.h"

namespace pyg {
namespace ops {

namespace {

using torch::autograd::AutogradContext;
using torch::autograd::variable_list;

// Expands a CSR pointer `rowptr` into the row indices of its non-zeros.
at::Tensor ptr2ind(const at::Tensor& rowptr, int64_t numel) {
  const auto M = rowptr.numel() - 1;
  return at::repeat_interleave(at::arange(M, rowptr.options()), rowptr.diff(),
                               /*dim=*/0, /*output_size=*/numel);
}

class SpMM : public torch::autograd::Function<SpMM> {
 public:
  static variable_list forward(AutogradContext* ctx,
                               const at::Tensor& rowptr,
                               const at::Tensor& col,
                               const std::optional<at::Tensor>& value,
                               const at::Tensor& mat,
                               reduction_string_t reduce,
                               const std::optional<at::Tensor>& row,
                               const std::optional<at::Tensor>& colptr,
                               const std::optional<at::Tensor>& csr2csc) {
    at::AutoDispatchBelowADInplaceOrView g;
    auto [out, arg_out] =
        spmm(rowptr, col, value, mat, reduce, row, colptr, csr2csc);

    ctx->saved_data["reduce"] = std::string(reduce);
    ctx->saved_data["has_value"] = value.has_value();
    ctx->save_for_backward({
        rowptr,
        col,
        value.value_or(at::Tensor()),
        mat,
        arg_out,
        row.value_or(at::Tensor()),
        colptr.value_or(at::Tensor()),
        csr2csc.value_or(at::Tensor()),
    });
    ctx->mark_non_differentiable({arg_out});
    return {out, arg_out};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grad_outs) {
    const auto grad_out = grad_outs[0].contiguous();
    const auto saved = ctx->get_saved_variables();
    const auto rowptr = saved[0], col = saved[1], value = saved[2],
               mat = saved[3], arg_out = saved[4];
    auto row = saved[5], colptr = saved[6], csr2csc = saved[7];
    const auto reduce =
        to_reduction_type(ctx->saved_data["reduce"].toStringRef());
    const auto has_value = ctx->saved_data["has_value"].toBool();

    const bool value_requires_grad =
        has_value && torch::autograd::any_variable_requires_grad({value});
    const bool mat_requires_grad =
        torch::autograd::any_variable_requires_grad({mat});

    const auto dtype = mat.scalar_type();
    const auto acc_dtype = at::toOpMathType(dtype);
    at::Tensor grad_value, grad_mat;

    if (reduce == ReductionType::SUM || reduce == ReductionType::MEAN) {
      if ((value_requires_grad || mat_requires_grad) && !row.defined())
        row = ptr2ind(rowptr, col.numel());

      if (value_requires_grad) {
        grad_value =
            spmm_value_backward(row, rowptr, col, mat, grad_out,
                                reduce == ReductionType::SUM ? "sum" : "mean");
      }

      if (mat_requires_grad) {
        const auto M = rowptr.numel() - 1;
        const auto N = mat.size(-2);
        if (!csr2csc.defined())
          csr2csc = (col * M + row).argsort();
        if (!colptr.defined())
          colptr = at::_convert_indices_from_coo_to_csr(
              col.index_select(0, csr2csc), N);

        const auto row_t = row.index_select(0, csr2csc);
        std::optional<at::Tensor> value_t;
        auto grad = grad_out;
        if (reduce == ReductionType::SUM) {
          if (has_value)
            value_t = value.index_select(0, csr2csc);
        } else {
          // High-degree rows can have a count larger than the FP16 range.
          grad = grad.to(acc_dtype);
          auto count =
              rowptr.diff().index_select(0, row_t).to(acc_dtype).clamp_min_(1);
          value_t = has_value ? value.index_select(0, csr2csc) / count
                              : count.reciprocal_();
        }
        grad_mat = std::get<0>(spmm(colptr, row_t, value_t, grad, "sum",
                                    std::nullopt, std::nullopt, std::nullopt))
                       .to(dtype);
      }
    } else if (col.numel() == 0) {  // MIN / MAX without any non-zeros.
      if (value_requires_grad)
        grad_value = at::zeros_like(value);
      if (mat_requires_grad)
        grad_mat = at::zeros_like(mat);
    } else {  // MIN / MAX
      const auto invalid_arg_mask = arg_out == col.size(0);
      const auto arg = arg_out.masked_fill(invalid_arg_mask, 0);
      const auto ind = col.index_select(0, arg.flatten()).view_as(arg);

      const auto grad = grad_out.to(acc_dtype);
      if (value_requires_grad) {
        auto out = mat.gather(-2, ind).to(acc_dtype).mul_(grad);
        out.masked_fill_(invalid_arg_mask, 0);
        grad_value = at::zeros_like(value, value.options().dtype(acc_dtype))
                         .scatter_add_(0, arg.flatten(), out.flatten())
                         .to(dtype);
      }

      if (mat_requires_grad) {
        auto val =
            has_value
                ? value.index_select(0, arg.flatten()).view_as(arg).mul(grad)
                : grad.clone();
        val.masked_fill_(invalid_arg_mask, 0);
        grad_mat = at::zeros_like(mat, mat.options().dtype(acc_dtype))
                       .scatter_add_(-2, ind, val)
                       .to(dtype);
      }
    }

    return {at::Tensor(), at::Tensor(), grad_value,   grad_mat,
            at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
  }
};

std::tuple<at::Tensor, at::Tensor> spmm_autograd(
    const at::Tensor& rowptr,
    const at::Tensor& col,
    const std::optional<at::Tensor>& value,
    const at::Tensor& mat,
    reduction_string_t reduce,
    const std::optional<at::Tensor>& row,
    const std::optional<at::Tensor>& colptr,
    const std::optional<at::Tensor>& csr2csc) {
  auto result =
      SpMM::apply(rowptr, col, value, mat, reduce, row, colptr, csr2csc);
  return std::make_tuple(result[0], result[1]);
}

}  // namespace

TORCH_LIBRARY_IMPL(pyg, Autograd, m) {
  m.impl(TORCH_SELECTIVE_NAME("pyg::spmm"), TORCH_FN(spmm_autograd));
}

}  // namespace ops
}  // namespace pyg
