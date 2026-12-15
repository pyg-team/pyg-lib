from typing import Any

import pytest
import torch
from torch.autograd import gradcheck

import pyg_lib
from pyg_lib.testing import withCUDA

REDUCTIONS = ['sum', 'mean', 'min', 'max']
DTYPES = [
    torch.half,
    torch.bfloat16,
    torch.float,
    torch.double,
    torch.int,
    torch.long,
]

SEGMENT_TESTS = [
    {
        'src': [1, 2, 3, 4, 5, 6],
        'index': [0, 0, 1, 1, 1, 3],
        'indptr': [0, 2, 5, 5, 6],
        'sum': [3, 12, 0, 6],
        'mean': [1.5, 4, 0, 6],
        'min': [1, 3, 0, 6],
        'arg_min': [0, 2, 6, 5],
        'max': [2, 5, 0, 6],
        'arg_max': [1, 4, 6, 5],
    },
    {
        'src': [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10], [11, 12]],
        'index': [0, 0, 1, 1, 1, 3],
        'indptr': [0, 2, 5, 5, 6],
        'sum': [[4, 6], [21, 24], [0, 0], [11, 12]],
        'mean': [[2, 3], [7, 8], [0, 0], [11, 12]],
        'min': [[1, 2], [5, 6], [0, 0], [11, 12]],
        'arg_min': [[0, 0], [2, 2], [6, 6], [5, 5]],
        'max': [[3, 4], [9, 10], [0, 0], [11, 12]],
        'arg_max': [[1, 1], [4, 4], [6, 6], [5, 5]],
    },
    {
        'src': [[1, 3, 5, 7, 9, 11], [2, 4, 6, 8, 10, 12]],
        'index': [[0, 0, 1, 1, 1, 3], [0, 0, 0, 1, 1, 2]],
        'indptr': [[0, 2, 5, 5, 6], [0, 3, 5, 6, 6]],
        'sum': [[4, 21, 0, 11], [12, 18, 12, 0]],
        'mean': [[2, 7, 0, 11], [4, 9, 12, 0]],
        'min': [[1, 5, 0, 11], [2, 8, 12, 0]],
        'arg_min': [[0, 2, 6, 5], [0, 3, 5, 6]],
        'max': [[3, 9, 0, 11], [6, 10, 12, 0]],
        'arg_max': [[1, 4, 6, 5], [2, 4, 5, 6]],
    },
    {
        'src': [[[1, 2], [3, 4], [5, 6]], [[7, 9], [10, 11], [12, 13]]],
        'index': [[0, 0, 1], [0, 2, 2]],
        'indptr': [[0, 2, 3, 3], [0, 1, 1, 3]],
        'sum': [[[4, 6], [5, 6], [0, 0]], [[7, 9], [0, 0], [22, 24]]],
        'mean': [[[2, 3], [5, 6], [0, 0]], [[7, 9], [0, 0], [11, 12]]],
        'min': [[[1, 2], [5, 6], [0, 0]], [[7, 9], [0, 0], [10, 11]]],
        'arg_min': [[[0, 0], [2, 2], [3, 3]], [[0, 0], [3, 3], [1, 1]]],
        'max': [[[3, 4], [5, 6], [0, 0]], [[7, 9], [0, 0], [12, 13]]],
        'arg_max': [[[1, 1], [2, 2], [3, 3]], [[0, 0], [3, 3], [2, 2]]],
    },
    {
        'src': [[1, 3], [2, 4]],
        'index': [[0, 0], [0, 0]],
        'indptr': [[0, 2], [0, 2]],
        'sum': [[4], [6]],
        'mean': [[2], [3]],
        'min': [[1], [2]],
        'arg_min': [[0], [0]],
        'max': [[3], [4]],
        'arg_max': [[1], [1]],
    },
    {
        'src': [[[1, 1], [3, 3]], [[2, 2], [4, 4]]],
        'index': [[0, 0], [0, 0]],
        'indptr': [[0, 2], [0, 2]],
        'sum': [[[4, 4]], [[6, 6]]],
        'mean': [[[2, 2]], [[3, 3]]],
        'min': [[[1, 1]], [[2, 2]]],
        'arg_min': [[[0, 0]], [[0, 0]]],
        'max': [[[3, 3]], [[4, 4]]],
        'arg_max': [[[1, 1]], [[1, 1]]],
    },
]

GATHER_TESTS = [
    {
        'src': [1, 2, 3, 4],
        'index': [0, 0, 1, 1, 1, 3],
        'indptr': [0, 2, 5, 5, 6],
        'expected': [1, 1, 2, 2, 2, 4],
    },
    {
        'src': [[1, 2], [3, 4], [5, 6], [7, 8]],
        'index': [0, 0, 1, 1, 1, 3],
        'indptr': [0, 2, 5, 5, 6],
        'expected': [[1, 2], [1, 2], [3, 4], [3, 4], [3, 4], [7, 8]],
    },
    {
        'src': [[1, 3, 5, 7], [2, 4, 6, 8]],
        'index': [[0, 0, 1, 1, 1, 3], [0, 0, 0, 1, 1, 2]],
        'indptr': [[0, 2, 5, 5, 6], [0, 3, 5, 6, 6]],
        'expected': [[1, 1, 3, 3, 3, 7], [2, 2, 2, 4, 4, 6]],
    },
    {
        'src': [[[1, 2], [3, 4], [5, 6]], [[7, 9], [10, 11], [12, 13]]],
        'index': [[0, 0, 1], [0, 2, 2]],
        'indptr': [[0, 2, 3, 3], [0, 1, 1, 3]],
        'expected': [[[1, 2], [1, 2], [3, 4]], [[7, 9], [12, 13], [12, 13]]],
    },
    {
        'src': [[1], [2]],
        'index': [[0, 0], [0, 0]],
        'indptr': [[0, 2], [0, 2]],
        'expected': [[1, 1], [2, 2]],
    },
    {
        'src': [[[1, 1]], [[2, 2]]],
        'index': [[0, 0], [0, 0]],
        'indptr': [[0, 2], [0, 2]],
        'expected': [[[1, 1], [1, 1]], [[2, 2], [2, 2]]],
    },
]


def tensor(x: Any, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.tensor(x, device=device).to(dtype)


@withCUDA
@pytest.mark.parametrize('test', SEGMENT_TESTS)
@pytest.mark.parametrize('reduce', REDUCTIONS)
@pytest.mark.parametrize('dtype', DTYPES)
def test_segment_forward(test, reduce, dtype, device):
    src = tensor(test['src'], dtype, device)
    index = tensor(test['index'], torch.long, device)
    indptr = tensor(test['indptr'], torch.long, device)
    expected = tensor(test[reduce], dtype, device)

    out = pyg_lib.ops.segment_csr(src, indptr, reduce=reduce)
    assert out.dtype == dtype
    assert torch.equal(out, expected)

    out = pyg_lib.ops.segment_coo(src, index, reduce=reduce)
    assert out.dtype == dtype
    assert torch.equal(out, expected)

    if reduce in ['min', 'max']:
        arg_expected = tensor(test[f'arg_{reduce}'], torch.long, device)
        _, arg = getattr(torch.ops.pyg, f'segment_{reduce}_csr')(src, indptr)
        assert torch.equal(arg, arg_expected)
        _, arg = getattr(torch.ops.pyg, f'segment_{reduce}_coo')(src, index)
        assert torch.equal(arg, arg_expected)


@withCUDA
@pytest.mark.parametrize(
    'dtype',
    [torch.uint8, torch.int8, torch.int16, torch.int32],
)
@pytest.mark.parametrize('shape', [(256,), (256, 2)])
def test_segment_mean_wide_integer_accumulation(dtype, shape, device):
    # Both the sum and (for 8-bit inputs) the length exceed the source dtype.
    src = torch.full(shape, torch.iinfo(dtype).max, dtype=dtype, device=device)
    indptr = torch.tensor([0, 256], device=device)
    index = torch.zeros(256, dtype=torch.long, device=device)

    for out in [
        pyg_lib.ops.segment_mean_csr(src, indptr),
        pyg_lib.ops.segment_mean_coo(src, index),
    ]:
        assert out.dtype == dtype
        assert torch.equal(out, src[:1])


@withCUDA
@pytest.mark.parametrize('dtype', [torch.int8, torch.int32, torch.long])
def test_segment_mean_integer_rounding_and_out(dtype, device):
    src = torch.tensor([-2, -1, 100, 100], dtype=dtype, device=device)
    indptr = torch.tensor([0, 2, 2, 4], device=device)
    index = torch.tensor([0, 0, 2, 2], device=device)

    # CSR truncates toward zero and overwrites every row.
    out = src.new_full((3,), 10)
    result = pyg_lib.ops.segment_mean_csr(src, indptr, out=out)
    assert result.data_ptr() == out.data_ptr()
    assert out.tolist() == [-1, 0, 100]

    # COO rounds down and overwrites only the buckets present in index.
    out = src.new_full((3,), 10)
    result = pyg_lib.ops.segment_mean_coo(src, index, out=out)
    assert result.data_ptr() == out.data_ptr()
    assert out.tolist() == [-2, 10, 100]


@withCUDA
@pytest.mark.parametrize('test', SEGMENT_TESTS)
@pytest.mark.parametrize('reduce', REDUCTIONS)
def test_segment_non_contiguous(test, reduce, device):
    src = tensor(test['src'], torch.float, device)
    index = tensor(test['index'], torch.long, device)
    indptr = tensor(test['indptr'], torch.long, device)
    expected = tensor(test[reduce], torch.float, device)

    if src.dim() > 1:
        src = src.transpose(0, 1).contiguous().transpose(0, 1)
    if index.dim() > 1:
        index = index.transpose(0, 1).contiguous().transpose(0, 1)
    if indptr.dim() > 1:
        indptr = indptr.transpose(0, 1).contiguous().transpose(0, 1)

    assert torch.equal(
        pyg_lib.ops.segment_csr(src, indptr, reduce=reduce),
        expected,
    )
    out = pyg_lib.ops.segment_coo(src, index, reduce=reduce)
    assert torch.equal(out, expected)


@withCUDA
@pytest.mark.parametrize('test', SEGMENT_TESTS)
@pytest.mark.parametrize('reduce', REDUCTIONS)
def test_segment_backward(test, reduce, device):
    src = tensor(test['src'], torch.double, device).requires_grad_()
    index = tensor(test['index'], torch.long, device)
    indptr = tensor(test['indptr'], torch.long, device)

    assert gradcheck(
        lambda x: pyg_lib.ops.segment_csr(x, indptr, reduce=reduce),
        (src,),
    )
    assert gradcheck(
        lambda x: pyg_lib.ops.segment_coo(x, index, reduce=reduce),
        (src,),
    )


@withCUDA
@pytest.mark.parametrize('reduce', REDUCTIONS)
def test_segment_matches_scatter(reduce, device):
    src = torch.randn(100, 8, device=device)
    index = torch.randint(0, 30, (100,), device=device).sort()[0]
    indptr = torch.zeros(33, dtype=torch.long, device=device)
    indptr[1:] = torch.bincount(index, minlength=32).cumsum(0)

    expected = pyg_lib.ops.scatter(src, index, 0, dim_size=32, reduce=reduce)
    out = pyg_lib.ops.segment_csr(src, indptr, reduce=reduce)
    assert torch.allclose(out, expected, atol=1e-6)
    out = pyg_lib.ops.segment_coo(src, index, dim_size=32, reduce=reduce)
    assert torch.allclose(out, expected, atol=1e-6)


@withCUDA
def test_segment_csr_offset_indptr(device):
    # `indptr` does not need to start at zero or end at `src.size(0)`:
    src = torch.arange(6, dtype=torch.double, device=device)
    indptr = torch.tensor([1, 3, 4], device=device)
    out = pyg_lib.ops.segment_csr(src, indptr)
    assert out.tolist() == [3.0, 3.0]

    src.requires_grad_()
    for reduce in REDUCTIONS:
        assert gradcheck(
            lambda x: pyg_lib.ops.segment_csr(x, indptr, reduce=reduce),
            (src,),
        )


@withCUDA
@pytest.mark.parametrize('test', GATHER_TESTS)
@pytest.mark.parametrize('dtype', DTYPES)
def test_gather_forward(test, dtype, device):
    src = tensor(test['src'], dtype, device)
    index = tensor(test['index'], torch.long, device)
    indptr = tensor(test['indptr'], torch.long, device)
    expected = tensor(test['expected'], dtype, device)

    assert torch.equal(pyg_lib.ops.gather_csr(src, indptr), expected)
    assert torch.equal(pyg_lib.ops.gather_coo(src, index), expected)


@withCUDA
@pytest.mark.parametrize('test', GATHER_TESTS)
def test_gather_backward(test, device):
    src = tensor(test['src'], torch.double, device).requires_grad_()
    index = tensor(test['index'], torch.long, device)
    indptr = tensor(test['indptr'], torch.long, device)

    assert gradcheck(lambda x: pyg_lib.ops.gather_csr(x, indptr), (src,))
    assert gradcheck(lambda x: pyg_lib.ops.gather_coo(x, index), (src,))


@withCUDA
@pytest.mark.parametrize('reduce', REDUCTIONS)
def test_segment_zero_elements(reduce, device):
    x = torch.randn(0, 0, 0, 16, device=device, requires_grad=True)
    index = torch.tensor([], dtype=torch.long, device=device)
    indptr = torch.tensor([], dtype=torch.long, device=device)

    out = pyg_lib.ops.segment_coo(x, index, dim_size=0, reduce=reduce)
    out.backward(torch.randn_like(out))
    assert out.size() == (0, 0, 0, 16)

    out = pyg_lib.ops.gather_coo(x, index)
    out.backward(torch.randn_like(out))
    assert out.size() == (0, 0, 0, 16)

    out = pyg_lib.ops.segment_csr(x, indptr, reduce=reduce)
    out.backward(torch.randn_like(out))
    assert out.size() == (0, 0, 0, 16)

    out = pyg_lib.ops.gather_csr(x, indptr)
    out.backward(torch.randn_like(out))
    assert out.size() == (0, 0, 0, 16)


@pytest.mark.parametrize('reduce', REDUCTIONS)
def test_segment_coo_unsorted_index(reduce):
    src = torch.randn(4)
    index = torch.tensor([0, 2, 1, 3])
    with pytest.raises(RuntimeError, match='sorted'):
        pyg_lib.ops.segment_coo(src, index, reduce=reduce)
