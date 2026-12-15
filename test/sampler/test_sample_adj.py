import pytest
import torch

import pyg_lib


def graph():
    # 0 -> {1, 2, 3}, 1 -> {0, 2}, 2 -> {3}, 3 -> {}, 4 -> {0, 1, 2, 3}
    rowptr = torch.tensor([0, 3, 5, 6, 6, 10])
    col = torch.tensor([1, 2, 3, 0, 2, 3, 0, 1, 2, 3])
    return rowptr, col


def check_sample(rowptr, col, idx, out, num_neighbors, replace):
    out_rowptr, out_col, n_id, e_id = out
    assert out_rowptr.numel() == idx.numel() + 1
    assert out_rowptr[0] == 0 and out_rowptr[-1] == out_col.numel()
    assert out_col.numel() == e_id.numel()
    assert torch.equal(n_id[: idx.numel()], idx)
    assert n_id.unique().numel() == n_id.numel()

    for i, v in enumerate(idx.tolist()):
        start, end = out_rowptr[i], out_rowptr[i + 1]
        deg = int(rowptr[v + 1] - rowptr[v])
        if num_neighbors < 0:
            assert end - start == deg
        elif replace:
            assert end - start == (num_neighbors if deg > 0 else 0)
        else:
            assert end - start == min(deg, num_neighbors)

        e = e_id[start:end]
        assert ((e >= rowptr[v]) & (e < rowptr[v + 1])).all()
        if not replace:
            assert e.unique().numel() == e.numel()
        # Local column indices map to the global targets of sampled edges:
        assert torch.equal(n_id[out_col[start:end]], col[e])
        # Columns are sorted within each row:
        assert (out_col[start:end].diff() >= 0).all()


@pytest.mark.parametrize('num_neighbors', [-1, 0, 1, 2, 5])
@pytest.mark.parametrize('replace', [False, True])
def test_sample_adj(num_neighbors, replace):
    rowptr, col = graph()
    idx = torch.tensor([4, 0, 3])
    for _ in range(10):
        out = pyg_lib.sampler.sample_adj(
            rowptr,
            col,
            idx,
            num_neighbors,
            replace,
        )
        check_sample(rowptr, col, idx, out, num_neighbors, replace)


def test_sample_adj_full():
    rowptr, col = graph()
    idx = torch.tensor([1, 0])
    out_rowptr, out_col, n_id, e_id = pyg_lib.sampler.sample_adj(
        rowptr,
        col,
        idx,
        -1,
    )
    assert out_rowptr.tolist() == [0, 2, 5]
    assert n_id.tolist() == [1, 0, 2, 3]
    assert out_col.tolist() == [1, 2, 0, 2, 3]
    assert e_id.tolist() == [3, 4, 0, 1, 2]


def test_sample_adj_empty():
    rowptr, col = graph()
    idx = torch.empty(0, dtype=torch.long)
    out_rowptr, out_col, n_id, e_id = pyg_lib.sampler.sample_adj(
        rowptr,
        col,
        idx,
        2,
    )
    assert out_rowptr.tolist() == [0]
    assert out_col.numel() == n_id.numel() == e_id.numel() == 0


@pytest.mark.parametrize(
    'rowptr, seed',
    [
        ([0, 1], -1),
        ([0, 1], 1),
        ([-1, 1], 0),
        ([1, 0], 0),
        ([0, 2], 0),
    ],
)
def test_invalid_csr(rowptr, seed):
    args = torch.tensor(rowptr), torch.tensor([0]), torch.tensor([seed])
    with pytest.raises(RuntimeError, match='out of bounds|Invalid rowptr'):
        pyg_lib.sampler.sample_adj(*args, -1)
    with pytest.raises(RuntimeError, match='out of bounds|Invalid rowptr'):
        pyg_lib.sampler.ego_k_hop_sample_adj(*args, 1, -1)


def test_sample_adj_uniform():
    # Modulo reduction of 16 random bits would put half of the draws in
    # the first third of this row.
    degree = 3 * 2**14
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(12345)
        _, _, _, edges = pyg_lib.sampler.sample_adj(
            torch.tensor([0, degree]),
            torch.arange(degree),
            torch.tensor([0]),
            10000,
            replace=True,
        )
    assert abs((edges < degree // 3).float().mean().item() - 1 / 3) < 0.05


@pytest.mark.parametrize('depth', [0, 1, 2, 8])
def test_ego_k_hop_sample_adj_full(depth):
    rowptr, col = graph()
    idx = torch.tensor([2, 1, 4])
    out_rowptr, out_col, n_id, e_id, ptr, root_n_id = (
        pyg_lib.sampler.ego_k_hop_sample_adj(rowptr, col, idx, depth, -1)
    )

    dense = torch.zeros(5, 5, dtype=torch.bool)
    dense[torch.arange(5).repeat_interleave(rowptr.diff()), col] = True
    hop = torch.eye(5, dtype=torch.bool)
    for _ in range(depth):
        hop = hop | (hop.float() @ dense.float()).bool()

    assert ptr.numel() == idx.numel() + 1 and ptr[0] == 0
    assert out_rowptr.numel() == n_id.numel() + 1
    for g, v in enumerate(idx.tolist()):
        nodes = n_id[ptr[g] : ptr[g + 1]]
        # Each ego-network holds exactly the sorted `depth`-hop neighborhood:
        assert nodes.tolist() == hop[v].nonzero().view(-1).tolist()
        assert n_id[root_n_id[g]] == v

        # The adjacency is the induced subgraph:
        for i in range(ptr[g], ptr[g + 1]):
            u = int(n_id[i])
            start, end = out_rowptr[i], out_rowptr[i + 1]
            targets = n_id[out_col[start:end]]
            assert (
                (out_col[start:end] >= ptr[g])
                & (out_col[start:end] < ptr[g + 1])
            ).all()
            expected = [
                w
                for w in col[rowptr[u] : rowptr[u + 1]].tolist()
                if w in nodes.tolist()
            ]
            assert targets.tolist() == expected
            assert torch.equal(col[e_id[start:end]], targets)


@pytest.mark.parametrize('replace', [False, True])
def test_ego_k_hop_sample_adj(replace):
    rowptr, col = graph()
    idx = torch.tensor([4, 0])
    out = pyg_lib.sampler.ego_k_hop_sample_adj(rowptr, col, idx, 2, 1, replace)
    out_rowptr, out_col, n_id, e_id, ptr, root_n_id = out
    assert torch.equal(n_id[root_n_id], idx)
    # Root and at most one neighbor per hop and frontier node:
    assert ptr.diff().max() <= 1 + 1 + 1
    assert torch.equal(col[e_id], n_id[out_col])


def test_ego_k_hop_sample_adj_empty():
    rowptr, col = graph()
    idx = torch.empty(0, dtype=torch.long)
    out = pyg_lib.sampler.ego_k_hop_sample_adj(rowptr, col, idx, 2, -1)
    assert out[0].tolist() == [0]
    assert out[4].tolist() == [0]
    assert all(t.numel() == 0 for t in (out[1], out[2], out[3], out[5]))


def test_ego_k_hop_sample_adj_invalid_neighbor():
    with pytest.raises(RuntimeError, match='out of bounds'):
        pyg_lib.sampler.ego_k_hop_sample_adj(
            torch.tensor([0, 1]),
            torch.tensor([1]),
            torch.tensor([0]),
            1,
            -1,
        )


def test_ego_k_hop_sample_adj_replace():
    # Even when fanout equals degree, a neighbor can be drawn twice.
    rowptr = torch.tensor([0, 2, 2, 2])
    col = torch.tensor([1, 2])
    roots = torch.zeros(64, dtype=torch.long)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(12345)
        out = pyg_lib.sampler.ego_k_hop_sample_adj(
            rowptr,
            col,
            roots,
            1,
            2,
            replace=True,
        )
    assert set(out[4].diff().tolist()) == {2, 3}
