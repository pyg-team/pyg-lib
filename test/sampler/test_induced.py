import pytest
import torch

from pyg_lib.sampler import hetero_neighbor_sample, neighbor_sample


@pytest.mark.parametrize('csc', [False, True])
@pytest.mark.parametrize('return_edge_id', [False, True])
@pytest.mark.parametrize('dtype', [torch.int32, torch.int64])
def test_induced_neighbor_sample(csc, return_edge_id, dtype):
    ptr = torch.tensor([0, 2, 5, 7, 9, 9], dtype=dtype)
    index = torch.tensor([1, 2, 0, 2, 4, 0, 3, 2, 3], dtype=dtype)
    seed = torch.tensor([2], dtype=dtype)
    row, col, node, edge, node_counts, edge_counts = neighbor_sample(
        ptr,
        index,
        seed,
        [-1, -1],
        csc=csc,
        directed=False,
        return_edge_id=return_edge_id,
    )
    # Keep the final frontier's internal edges, but exclude node 4.
    assert node.tolist() == [2, 0, 3, 1]
    assert node_counts == [1, 2, 1]
    assert edge_counts == [5, 3]
    if csc:
        row, col = col, row
    assert row.dtype == col.dtype == node.dtype == dtype
    assert row.tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    assert col.tolist() == [1, 2, 3, 0, 0, 2, 1, 0]
    if return_edge_id:
        assert edge.tolist() == [5, 6, 0, 1, 7, 8, 2, 3]
    else:
        assert edge is None


def test_induced_neighbor_sample_csc_direction():
    # The only edge is 0 -> 1. Sampling starts at the destination in CSC.
    ptr = torch.tensor([0, 0, 1])
    index = torch.tensor([0])
    for seed in [0, 1]:
        row, col, node, edge, _, _ = neighbor_sample(
            ptr,
            index,
            torch.tensor([seed]),
            [1],
            csc=True,
            directed=False,
        )
        assert node.tolist() == ([1, 0] if seed else [0])
        assert row.tolist() == ([1] if seed else [])
        assert col.tolist() == edge.tolist() == ([0] if seed else [])


def test_induced_neighbor_sample_replacement():
    # Repeated draws of 0 -> 1 must not add edges. Both parallel edges
    # 1 -> 0 survive, pointing at the first occurrence of the repeated seed.
    row, col, node, edge, _, counts = neighbor_sample(
        torch.tensor([0, 1, 3]),
        torch.tensor([1, 0, 0]),
        torch.tensor([0, 0]),
        [3],
        replace=True,
        directed=False,
    )
    assert node.tolist() == [0, 0, 1]
    assert row.tolist() == [0, 1, 2, 2]
    assert col.tolist() == [2, 2, 0, 0]
    assert edge.tolist() == [0, 0, 1, 2]
    assert counts == [4]


@pytest.mark.parametrize('csc', [False, True])
@pytest.mark.parametrize('return_edge_id', [False, True])
def test_hetero_induced_neighbor_sample(csc, return_edge_id):
    src, dst = ('b', 'a') if csc else ('a', 'b')
    rel, other = (src, 'r', dst), (src, 's', dst)
    row, col, node, edge, node_counts, edge_counts = hetero_neighbor_sample(
        {rel: torch.tensor([0, 1, 3]), other: torch.tensor([0, 1, 4])},
        {rel: torch.tensor([0, 3, 1]), other: torch.tensor([1, 3, 2, 0])},
        {'a': torch.tensor([1]), 'b': torch.tensor([0])},
        {rel: [-1], other: [0]},
        csc=csc,
        directed=False,
        return_edge_id=return_edge_id,
    )
    assert node['a'].tolist() == [1]
    assert node['b'].tolist() == [0, 3, 1]
    assert node_counts == {'a': [1, 0], 'b': [1, 2]}
    # Include edges of the relation with zero fanout if both nodes are present.
    assert edge_counts == {rel: [2], other: [2]}
    if csc:
        row, col = col, row
    assert row[rel].tolist() == row[other].tolist() == [0, 0]
    assert col[rel].tolist() == [1, 2]
    assert col[other].tolist() == [1, 0]
    if return_edge_id:
        assert edge[rel].tolist() == [1, 2]
        assert edge[other].tolist() == [1, 3]
    else:
        assert edge is None


def test_induced_neighbor_sample_empty():
    ptr = torch.tensor([0, 1])
    index = torch.tensor([0])
    seed = torch.empty(0, dtype=torch.long)
    out = neighbor_sample(ptr, index, seed, [-1], directed=False)
    assert all(t.numel() == 0 for t in out[:4])
    assert out[4:] == ([0, 0], [0])
    rel = ('a', 'r', 'b')
    out = hetero_neighbor_sample(
        {rel: ptr},
        {rel: index},
        {},
        {rel: [-1]},
        directed=False,
    )
    assert all(t.numel() == 0 for d in out[:4] for t in d.values())
    assert out[4:] == ({'a': [0, 0], 'b': [0, 0]}, {rel: [0]})


def test_induced_neighbor_sample_disjoint():
    ptr = torch.tensor([0, 1])
    index = torch.tensor([0])
    with pytest.raises(RuntimeError, match='requires disjoint=False'):
        neighbor_sample(ptr, index, index, [1], directed=False, disjoint=True)
    rel = ('a', 'r', 'a')
    with pytest.raises(RuntimeError, match='requires disjoint=False'):
        hetero_neighbor_sample(
            {rel: ptr},
            {rel: index},
            {'a': index},
            {rel: [1]},
            directed=False,
            disjoint=True,
        )
