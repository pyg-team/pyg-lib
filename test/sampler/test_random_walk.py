import pytest
import torch

from pyg_lib.sampler import random_walk
from pyg_lib.testing import withCUDA, withSeed


@withCUDA
@pytest.mark.parametrize('p,q', [(1.0, 1.0), (2.0, 0.5)])
@pytest.mark.parametrize('dtype', [torch.int32, torch.int64])
def test_random_walk_edges(device, p, q, dtype):
    # The last node is isolated. Parallel edges have distinct CSR positions.
    rowptr = torch.tensor([0, 2, 3, 3], dtype=dtype, device=device)
    col = torch.tensor([1, 0, 1, 0, 0], dtype=dtype, device=device)[::2]
    seed = torch.tensor([0, 0, 1, 0, 2], dtype=dtype, device=device)[::2]
    nodes, edges = random_walk(
        rowptr,
        col,
        seed,
        4,
        p,
        q,
        return_edge_indices=True,
    )
    assert nodes.tolist() == [[0, 1, 0, 1, 0], [1, 0, 1, 0, 1], [2] * 5]
    assert nodes.dtype == dtype
    assert edges.dtype == torch.long
    assert edges[2].tolist() == [-1] * 4
    assert torch.equal(col[edges[:2]], nodes[:2, 1:])
    assert (edges[:2] >= rowptr[nodes[:2, :-1]]).all()
    assert (edges[:2] < rowptr[nodes[:2, :-1] + 1]).all()
    assert torch.equal(random_walk(rowptr, col, seed, 4, p, q), nodes)


@withCUDA
@withSeed
@pytest.mark.parametrize('p,q', [(4.0, 0.5), (0.25, 2.0)])
def test_random_walk_bias(device, p, q):
    # After 0 -> 1, the candidates are a return (0), a neighbor of 0 (2)
    # and a distant node (3). Their relative weights are 1/p, 1 and 1/q.
    rowptr = torch.tensor([0, 1, 4, 5, 5], device=device)
    col = torch.tensor([1, 0, 2, 3, 0], device=device)
    seed = torch.zeros(8192, dtype=torch.long, device=device)
    nodes, edges = random_walk(
        rowptr,
        col,
        seed,
        2,
        p,
        q,
        return_edge_indices=True,
    )
    assert torch.equal(col[edges], nodes[:, 1:])
    weights = torch.tensor([1 / p, 1, 1 / q])
    counts = torch.bincount(edges[:, 1].cpu(), minlength=4)[1:]
    torch.testing.assert_close(
        counts / seed.numel(),
        weights / weights.sum(),
        rtol=0,
        atol=0.03,
    )
    torch.manual_seed(12345)
    assert torch.equal(random_walk(rowptr, col, seed, 2, p, q), nodes)


@withCUDA
@withSeed
def test_random_walk_no_return_edge(device):
    # A tiny p strongly favors a return, but neither candidate returns.
    rowptr = torch.tensor([0, 1, 3, 4, 4], device=device)
    col = torch.tensor([1, 2, 3, 0], device=device)
    seed = torch.zeros(8192, dtype=torch.long, device=device)
    nodes = random_walk(rowptr, col, seed, 2, p=1e-30, q=3)
    assert (nodes[:, 2] == 2).float().mean().item() == pytest.approx(
        0.75,
        abs=0.03,
    )


@withCUDA
@pytest.mark.parametrize('n,length', [(0, 3), (2, 0)])
def test_random_walk_empty(device, n, length):
    rowptr = torch.tensor([0, 0], device=device)
    col = torch.empty(0, dtype=torch.long, device=device)
    seed = torch.zeros(n, dtype=torch.long, device=device)
    nodes, edges = random_walk(
        rowptr,
        col,
        seed,
        length,
        p=2,
        return_edge_indices=True,
    )
    assert nodes.shape == (n, length + 1)
    assert edges.shape == (n, length)
    assert torch.equal(nodes[:, 0], seed)


@withCUDA
@pytest.mark.parametrize('p,q', [(0, 1), (1, -1), (float('inf'), 1)])
def test_random_walk_invalid_bias(device, p, q):
    rowptr = torch.tensor([0, 1], device=device)
    col = torch.tensor([0], device=device)
    with pytest.raises(RuntimeError, match='finite and positive'):
        random_walk(rowptr, col, col, 2, p, q)
