from typing import Any

import pytest
import torch
from torch.autograd import gradcheck

import pyg_lib
from pyg_lib.testing import onlyCUDA, withCUDA

REDUCTIONS = ['sum', 'mean', 'mul', 'min', 'max']
DTYPES = [
    torch.half,
    torch.bfloat16,
    torch.float,
    torch.double,
    torch.int,
    torch.long,
]

TESTS = [
    {
        'src': [1, 3, 2, 4, 5, 6],
        'index': [0, 1, 0, 1, 1, 3],
        'dim': -1,
        'sum': [3, 12, 0, 6],
        'mul': [2, 60, 1, 6],
        'mean': [1.5, 4, 0, 6],
        'min': [1, 3, 0, 6],
        'arg_min': [0, 1, 6, 5],
        'max': [2, 5, 0, 6],
        'arg_max': [2, 4, 6, 5],
    },
    {
        'src': [[1, 2], [5, 6], [3, 4], [7, 8], [9, 10], [11, 12]],
        'index': [0, 1, 0, 1, 1, 3],
        'dim': 0,
        'sum': [[4, 6], [21, 24], [0, 0], [11, 12]],
        'mul': [[1 * 3, 2 * 4], [5 * 7 * 9, 6 * 8 * 10], [1, 1], [11, 12]],
        'mean': [[2, 3], [7, 8], [0, 0], [11, 12]],
        'min': [[1, 2], [5, 6], [0, 0], [11, 12]],
        'arg_min': [[0, 0], [1, 1], [6, 6], [5, 5]],
        'max': [[3, 4], [9, 10], [0, 0], [11, 12]],
        'arg_max': [[2, 2], [4, 4], [6, 6], [5, 5]],
    },
    {
        'src': [[1, 5, 3, 7, 9, 11], [2, 4, 8, 6, 10, 12]],
        'index': [[0, 1, 0, 1, 1, 3], [0, 0, 1, 0, 1, 2]],
        'dim': 1,
        'sum': [[4, 21, 0, 11], [12, 18, 12, 0]],
        'mul': [[1 * 3, 5 * 7 * 9, 1, 11], [2 * 4 * 6, 8 * 10, 12, 1]],
        'mean': [[2, 7, 0, 11], [4, 9, 12, 0]],
        'min': [[1, 5, 0, 11], [2, 8, 12, 0]],
        'arg_min': [[0, 1, 6, 5], [0, 2, 5, 6]],
        'max': [[3, 9, 0, 11], [6, 10, 12, 0]],
        'arg_max': [[2, 4, 6, 5], [3, 4, 5, 6]],
    },
    {
        'src': [[[1, 2], [5, 6], [3, 4]], [[10, 11], [7, 9], [12, 13]]],
        'index': [[0, 1, 0], [2, 0, 2]],
        'dim': 1,
        'sum': [[[4, 6], [5, 6], [0, 0]], [[7, 9], [0, 0], [22, 24]]],
        'mul': [[[3, 8], [5, 6], [1, 1]], [[7, 9], [1, 1], [120, 11 * 13]]],
        'mean': [[[2, 3], [5, 6], [0, 0]], [[7, 9], [0, 0], [11, 12]]],
        'min': [[[1, 2], [5, 6], [0, 0]], [[7, 9], [0, 0], [10, 11]]],
        'arg_min': [[[0, 0], [1, 1], [3, 3]], [[1, 1], [3, 3], [0, 0]]],
        'max': [[[3, 4], [5, 6], [0, 0]], [[7, 9], [0, 0], [12, 13]]],
        'arg_max': [[[2, 2], [1, 1], [3, 3]], [[1, 1], [3, 3], [2, 2]]],
    },
    {
        'src': [[1, 3], [2, 4]],
        'index': [[0, 0], [0, 0]],
        'dim': 1,
        'sum': [[4], [6]],
        'mul': [[3], [8]],
        'mean': [[2], [3]],
        'min': [[1], [2]],
        'arg_min': [[0], [0]],
        'max': [[3], [4]],
        'arg_max': [[1], [1]],
    },
    {
        'src': [[[1, 1], [3, 3]], [[2, 2], [4, 4]]],
        'index': [[0, 0], [0, 0]],
        'dim': 1,
        'sum': [[[4, 4]], [[6, 6]]],
        'mul': [[[3, 3]], [[8, 8]]],
        'mean': [[[2, 2]], [[3, 3]]],
        'min': [[[1, 1]], [[2, 2]]],
        'arg_min': [[[0, 0]], [[0, 0]]],
        'max': [[[3, 3]], [[4, 4]]],
        'arg_max': [[[1, 1]], [[1, 1]]],
    },
]


def tensor(x: Any, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.tensor(x, device=device).to(dtype)


@withCUDA
@pytest.mark.parametrize('test', TESTS)
@pytest.mark.parametrize('reduce', REDUCTIONS)
@pytest.mark.parametrize('dtype', DTYPES)
def test_scatter_forward(test, reduce, dtype, device):
    src = tensor(test['src'], dtype, device)
    index = tensor(test['index'], torch.long, device)
    expected = tensor(test[reduce], dtype, device)

    out = pyg_lib.ops.scatter(src, index, test['dim'], reduce=reduce)
    assert out.dtype == dtype
    assert torch.equal(out, expected)

    if reduce in ['min', 'max']:
        fn = getattr(pyg_lib.ops, f'scatter_{reduce}')
        out, arg = fn(src, index, test['dim'])
        assert torch.equal(out, expected)
        assert torch.equal(
            arg,
            tensor(test[f'arg_{reduce}'], torch.long, device),
        )


@withCUDA
@pytest.mark.parametrize('test', TESTS)
@pytest.mark.parametrize('reduce', REDUCTIONS)
def test_scatter_non_contiguous(test, reduce, device):
    src = tensor(test['src'], torch.float, device)
    index = tensor(test['index'], torch.long, device)
    expected = tensor(test[reduce], torch.float, device)

    if src.dim() > 1:
        src = src.transpose(0, 1).contiguous().transpose(0, 1)
    if index.dim() > 1:
        index = index.transpose(0, 1).contiguous().transpose(0, 1)

    out = pyg_lib.ops.scatter(src, index, test['dim'], reduce=reduce)
    assert torch.equal(out, expected)


@withCUDA
@pytest.mark.parametrize('test', TESTS)
@pytest.mark.parametrize('reduce', REDUCTIONS)
def test_scatter_backward(test, reduce, device):
    src = tensor(test['src'], torch.double, device).requires_grad_()
    index = tensor(test['index'], torch.long, device)

    assert gradcheck(
        lambda x: pyg_lib.ops.scatter(x, index, test['dim'], reduce=reduce),
        (src,),
    )


@withCUDA
@pytest.mark.parametrize('reduce', REDUCTIONS)
def test_scatter_broadcasting(reduce, device):
    B, C, H, W = (4, 3, 8, 8)

    src = torch.randn((B, C, H, W), device=device)
    index = torch.randint(0, H, (H,), device=device)
    out = pyg_lib.ops.scatter(src, index, dim=2, dim_size=H, reduce=reduce)
    assert out.size() == (B, C, H, W)

    src = torch.randn((B, C, H, W), device=device)
    index = torch.randint(0, H, (B, 1, H, W), device=device)
    out = pyg_lib.ops.scatter(src, index, dim=2, dim_size=H, reduce=reduce)
    assert out.size() == (B, C, H, W)


@withCUDA
@pytest.mark.parametrize('reduce', ['sum', 'mean', 'mul', 'min', 'max'])
@pytest.mark.parametrize('dim', [0, 1])
def test_scatter_matches_torch(reduce, dim, device):
    src = torch.randn(50, 16, device=device)
    index = torch.randint(0, 12, (src.size(dim),), device=device)
    dim_size = 15  # Leave some output entries empty.

    out = pyg_lib.ops.scatter(
        src,
        index,
        dim,
        dim_size=dim_size,
        reduce=reduce,
    )

    size = list(src.size())
    size[dim] = dim_size
    index_b = index.view([-1 if i == dim else 1 for i in range(2)])
    index_b = index_b.expand_as(src)
    torch_reduce = {
        'sum': 'sum',
        'mean': 'mean',
        'mul': 'prod',
        'min': 'amin',
        'max': 'amax',
    }[reduce]
    expected = src.new_zeros(size).scatter_reduce_(
        dim,
        index_b,
        src,
        torch_reduce,
        include_self=False,
    )
    if reduce == 'mul':  # Empty products evaluate to one:
        count = src.new_zeros(size).scatter_add_(
            dim,
            index_b,
            torch.ones_like(src),
        )
        expected[count == 0] = 1
    assert torch.allclose(out, expected, atol=1e-5)

    if reduce in ['min', 'max']:
        fn = getattr(pyg_lib.ops, f'scatter_{reduce}')
        out, arg = fn(src, index, dim, dim_size=dim_size)
        valid = arg < src.size(dim)
        assert torch.equal(
            src.gather(dim, arg.clamp(max=src.size(dim) - 1))[valid],
            out[valid],
        )
        assert (out[~valid] == 0).all()


@withCUDA
@pytest.mark.parametrize('reduce', REDUCTIONS)
def test_scatter_zero_elements(reduce, device):
    x = torch.randn(0, 0, 0, 16, device=device, requires_grad=True)
    index = torch.tensor([], dtype=torch.long, device=device)

    out = pyg_lib.ops.scatter(x, index, dim=0, dim_size=0, reduce=reduce)
    out.backward(torch.randn_like(out))
    assert out.size() == (0, 0, 0, 16)

    out = pyg_lib.ops.scatter(
        x.new_zeros(0, 4),
        index,
        dim=0,
        dim_size=3,
        reduce=reduce,
    )
    expected = (
        torch.ones_like(out) if reduce == 'mul' else torch.zeros_like(out)
    )
    assert torch.equal(out, expected)


@withCUDA
def test_scatter_dim_size_inference(device):
    src = torch.tensor([1.0, 2.0, 3.0], device=device)
    index = torch.tensor([0, 4, 2], device=device)
    out = pyg_lib.ops.scatter(src, index)
    assert out.tolist() == [1.0, 0.0, 3.0, 0.0, 2.0]


def test_scatter_invalid_reduce():
    src = torch.randn(4)
    index = torch.tensor([0, 1, 0, 1])
    with pytest.raises(ValueError, match='Unknown reduce'):
        pyg_lib.ops.scatter(src, index, reduce='foo')


@withCUDA
@pytest.mark.parametrize('reduce', ['sum', 'mean', 'min', 'max'])
def test_segment_coo_unsorted_tail(reduce, device):
    # The largest index exceeds the size inferred from the row tails.
    index = torch.tensor([[0, 1, 1, 2], [0, 3, 4, 1]], device=device)
    src = torch.ones(2, 4, 2, device=device)
    with pytest.raises(RuntimeError, match='sorted'):
        pyg_lib.ops.segment_coo(src, index, reduce=reduce)


@pytest.mark.parametrize('reduce', ['sum', 'mean', 'min', 'max'])
@pytest.mark.parametrize('indices', [[0, 2, 1], [-1, 0, 1], [0, 1, 3]])
def test_segment_coo_validate_before_writing(reduce, indices):
    src = torch.ones(3)
    out = torch.tensor([2.0, 0.0, 0.0])
    before = out.clone()
    with pytest.raises(RuntimeError, match='index'):
        pyg_lib.ops.segment_coo(src, torch.tensor(indices), out, reduce=reduce)
    assert torch.equal(out, before)


@onlyCUDA
@pytest.mark.parametrize('features', [1, 128])
def test_segment_cuda_large_launch(features):
    # Each kernel needs more threads than can be resident at once.
    size = (1 << 21) // features
    src = torch.ones(size, features, dtype=torch.int32, device='cuda')
    ptr = torch.arange(size + 1, device='cuda')
    for reduce in ['sum', 'mean', 'min', 'max']:
        out = pyg_lib.ops.segment_csr(src, ptr, reduce=reduce)
        assert torch.equal(out, src)
    out = pyg_lib.ops.gather_csr(src, ptr, out=torch.zeros_like(src))
    assert torch.equal(out, src)
    out = pyg_lib.ops.gather_coo(src, ptr[:-1], out=torch.zeros_like(src))
    assert torch.equal(out, src)


@pytest.mark.parametrize('name', ['scatter', 'segment_coo', 'segment_csr'])
@pytest.mark.skipif(
    not hasattr(getattr(torch, 'jit', None), 'script'),
    reason='TorchScript is unavailable',
)
def test_scripted_reduction(name):
    src = torch.tensor([2.0, 4.0, 6.0])
    index = torch.tensor([0, 2, 3] if name == 'segment_csr' else [0, 0, 1])
    reduce = torch.jit.script(getattr(pyg_lib.ops, name))
    assert reduce(src, index, reduce='mean').tolist() == [3.0, 6.0]
