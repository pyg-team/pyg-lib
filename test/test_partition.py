import pytest
import torch

from pyg_lib.partition import WITH_METIS, metis


@pytest.mark.skipif(not WITH_METIS, reason='Requires METIS')
@pytest.mark.parametrize('recursive', [False, True])
def test_metis_triangle(recursive):
    # Coarsening a triangle can retain every edge. With older METIS the
    # temporary self-loop then overran the adjacency and edge weight buffers.
    ptr = torch.tensor([0, 2, 4, 6])
    col = torch.tensor([1, 2, 0, 2, 1, 0])
    part = metis(ptr, col, 2, recursive=recursive)
    assert part.shape == (3,)
    assert ((part >= 0) & (part < 2)).all()
