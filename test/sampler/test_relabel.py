import pytest
import torch

import pyg_lib


def test_relabel():
    col = torch.tensor([7, 1, 4, 1, 7, 2, 9, 1])[::2]
    idx = torch.tensor([4, 0, 4, 2])[::2]
    local, n_id = pyg_lib.sampler.relabel(col, idx)
    assert n_id.tolist() == [4, 4, 7, 9]
    assert local.tolist() == [2, 1, 2, 3]
    assert torch.equal(n_id[local], col)


@pytest.mark.parametrize('bipartite', [False, True])
@pytest.mark.parametrize('with_value', [False, True])
def test_relabel_one_hop(bipartite, with_value):
    rowptr = torch.tensor([0, 2, 3, 6, 6])
    col = torch.tensor([1, 2, 0, 3, 0, 1])
    idx = torch.tensor([2, 0])
    value = torch.arange(12, dtype=torch.float)[::2] if with_value else None

    ptr, local, out_value, n_id = pyg_lib.sampler.relabel_one_hop(
        rowptr,
        col,
        value,
        idx,
        bipartite,
    )

    assert ptr.tolist() == [0, 3, 5] + ([] if bipartite else [5, 5])
    assert n_id.tolist() == [2, 0, 3, 1]
    # Preserve CSR edge order, even if local IDs are unsorted.
    assert local.tolist() == [2, 1, 3, 3, 0]
    if with_value:
        assert torch.equal(out_value, value[[3, 4, 5, 0, 1]])
    else:
        assert out_value is None


def test_relabel_empty():
    empty = torch.empty(0, dtype=torch.long)
    idx = torch.tensor([0])
    local, nodes = pyg_lib.sampler.relabel(empty, idx)
    assert local.numel() == 0
    assert torch.equal(nodes, idx)
    ptr, local, value, nodes = pyg_lib.sampler.relabel_one_hop(
        idx,
        empty,
        empty.float(),
        empty,
        False,
    )
    assert ptr.tolist() == [0]
    assert local.numel() == nodes.numel() == value.numel() == 0


def test_relabel_invalid_input():
    ptr = torch.tensor([0, 1])
    col = torch.tensor([1])
    idx = torch.tensor([0])
    with pytest.raises(RuntimeError, match='torch.long'):
        pyg_lib.sampler.relabel(col.float(), idx)
    with pytest.raises(RuntimeError, match='out of bounds'):
        pyg_lib.sampler.relabel_one_hop(ptr, col, None, col, False)
    with pytest.raises(RuntimeError, match='Invalid rowptr'):
        pyg_lib.sampler.relabel_one_hop(ptr * 2, col, None, idx, False)
    with pytest.raises(RuntimeError, match='value'):
        pyg_lib.sampler.relabel_one_hop(ptr, col, col[:0], idx, False)
