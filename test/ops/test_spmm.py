from typing import Optional, Tuple

import pytest
import torch
from torch import Tensor
from torch.autograd import gradcheck

import pyg_lib
from pyg_lib.testing import withCUDA

REDUCTIONS = ['sum', 'mean', 'min', 'max']


def random_csr(
    M: int,
    N: int,
    E: int,
    device: torch.device,
) -> Tuple[Tensor, Tensor, Tensor]:
    idx = torch.randperm(M * N, device=device)[:E].sort()[0]
    row, col = idx // N, idx % N
    rowptr = torch.zeros(M + 1, dtype=torch.long, device=device)
    rowptr[1:] = torch.bincount(row, minlength=M).cumsum(0)
    return rowptr, col, row


def reference(
    row: Tensor,
    col: Tensor,
    value: Optional[Tensor],
    mat: Tensor,
    M: int,
    reduce: str,
) -> Tensor:
    msg = mat[..., col, :]
    if value is not None:
        msg = msg * value.view(-1, 1)
    size = list(mat.size())
    size[-2] = M
    index = row.view(-1, 1).expand_as(msg)
    torch_reduce = {
        'sum': 'sum',
        'mean': 'mean',
        'min': 'amin',
        'max': 'amax',
    }[reduce]
    return mat.new_zeros(size).scatter_reduce_(
        -2,
        index,
        msg,
        torch_reduce,
        include_self=False,
    )


@withCUDA
@pytest.mark.parametrize('reduce', REDUCTIONS)
@pytest.mark.parametrize('with_value', [False, True])
@pytest.mark.parametrize('batch_size', [None, 3])
@pytest.mark.parametrize('dtype', [torch.float, torch.double])
def test_spmm_forward(reduce, with_value, batch_size, dtype, device):
    M, N, K, E = 20, 15, 40, 60  # `K > 32` to cover multiple CUDA blocks.
    rowptr, col, row = random_csr(M, N, E, device)
    value = torch.rand(E, dtype=dtype, device=device) if with_value else None
    size = (N, K) if batch_size is None else (batch_size, N, K)
    mat = torch.randn(size, dtype=dtype, device=device)

    out = pyg_lib.ops.spmm(rowptr, col, value, mat, reduce)
    expected = reference(row, col, value, mat, M, reduce)
    assert out.size() == expected.size()
    assert torch.allclose(out, expected, atol=1e-5)

    if reduce in ['min', 'max']:
        out, arg = torch.ops.pyg.spmm(rowptr, col, value, mat, reduce)
        valid = arg < E
        # Every row without neighbors holds an invalid index:
        empty_rows = (rowptr.diff() == 0).view(-1, 1).expand(M, K)
        assert torch.equal(~valid, empty_rows.expand_as(valid))
        assert (col[arg[valid]] < N).all()


@withCUDA
@pytest.mark.parametrize('dtype', [torch.half, torch.bfloat16, torch.long])
def test_spmm_dtypes(dtype, device):
    M, N, K, E = 10, 8, 4, 30
    rowptr, col, row = random_csr(M, N, E, device)
    mat = torch.randint(-5, 5, (N, K), device=device).to(dtype)
    for reduce in ['sum', 'min', 'max']:
        out = pyg_lib.ops.spmm(rowptr, col, None, mat, reduce)
        expected = reference(row, col, None, mat.double(), M, reduce)
        assert out.dtype == dtype
        assert torch.equal(out.double(), expected)


@withCUDA
@pytest.mark.parametrize('reduce', REDUCTIONS)
@pytest.mark.parametrize('with_value', [False, True])
@pytest.mark.parametrize('precompute', [False, True])
def test_spmm_backward(reduce, with_value, precompute, device):
    M, N, K, E = 8, 6, 5, 20
    rowptr, col, row = random_csr(M, N, E, device)
    value = None
    if with_value:
        value = torch.rand(E, dtype=torch.double, device=device)
        value.requires_grad_()
    mat = torch.randn(2, N, K, dtype=torch.double, device=device)
    mat.requires_grad_()

    kwargs = {}
    if precompute:
        csr2csc = (col * M + row).argsort()
        colptr = torch.zeros(N + 1, dtype=torch.long, device=device)
        colptr[1:] = torch.bincount(col, minlength=N).cumsum(0)
        kwargs = dict(row=row, colptr=colptr, csr2csc=csr2csc)

    if with_value:
        assert gradcheck(
            lambda v, x: pyg_lib.ops.spmm(rowptr, col, v, x, reduce, **kwargs),
            (value, mat),
        )
    else:
        assert gradcheck(
            lambda x: pyg_lib.ops.spmm(rowptr, col, None, x, reduce, **kwargs),
            (mat,),
        )


@withCUDA
def test_spmm_matches_reference_grad(device):
    M, N, K, E = 30, 25, 16, 100
    rowptr, col, row = random_csr(M, N, E, device)
    value = torch.rand(E, device=device, requires_grad=True)
    mat = torch.randn(N, K, device=device, requires_grad=True)

    for reduce in REDUCTIONS:
        out = pyg_lib.ops.spmm(rowptr, col, value, mat, reduce)
        grad = torch.randn_like(out)
        g_value, g_mat = torch.autograd.grad(out, (value, mat), grad)

        expected = reference(row, col, value, mat, M, reduce)
        e_value, e_mat = torch.autograd.grad(expected, (value, mat), grad)

        assert torch.allclose(g_value, e_value, atol=1e-5)
        assert torch.allclose(g_mat, e_mat, atol=1e-5)


@withCUDA
@pytest.mark.parametrize('reduce', REDUCTIONS)
def test_spmm_empty(reduce, device):
    rowptr = torch.zeros(4, dtype=torch.long, device=device)
    col = torch.empty(0, dtype=torch.long, device=device)
    mat = torch.randn(5, 3, device=device, requires_grad=True)

    out = pyg_lib.ops.spmm(rowptr, col, None, mat, reduce)
    assert torch.equal(out, torch.zeros(3, 3, device=device))
    out.sum().backward()
    assert torch.equal(mat.grad, torch.zeros_like(mat))


def test_spmm_invalid_inputs():
    rowptr = torch.tensor([0, 1, 2])
    col = torch.tensor([0, 1])
    mat = torch.randn(2, 4)
    with pytest.raises(RuntimeError, match='does not support'):
        pyg_lib.ops.spmm(rowptr, col, None, mat, 'mul')
    with pytest.raises(RuntimeError, match='same data type'):
        pyg_lib.ops.spmm(rowptr, col, torch.ones(2, dtype=torch.double), mat)
