import pytest
import torch

import pyg_lib
from pyg_lib.testing import withCUDA


def set_diag(row, col, M, N, k, device):
    # Mirrors `torch_sparse.set_diag` on top of `non_diag_mask`:
    mask = pyg_lib.ops.non_diag_mask(row, col, M, N, k)
    start, num_diag = -k if k < 0 else 0, mask.numel() - row.numel()
    diag = torch.arange(start, start + num_diag, device=device)

    new_row = row.new_empty(mask.size(0))
    new_row[mask] = row
    new_row[~mask] = diag

    new_col = col.new_empty(mask.size(0))
    new_col[mask] = col
    new_col[~mask] = diag + k
    return new_row, new_col


@withCUDA
@pytest.mark.parametrize('k', [-3, -1, 0, 1, 2])
@pytest.mark.parametrize('shape', [(6, 6), (4, 7), (7, 4)])
def test_non_diag_mask(k, shape, device):
    M, N = shape
    dense = torch.rand(M, N, device=device) > 0.5
    diag_mask = torch.ones(M, N, dtype=torch.bool, device=device).diagonal(k)
    dense.diagonal(k)[diag_mask] = False  # Remove the `k`-th diagonal.
    row, col = dense.nonzero().t()

    new_row, new_col = set_diag(row, col, M, N, k, device)

    dense.diagonal(k)[diag_mask] = True
    expected_row, expected_col = dense.nonzero().t()
    assert torch.equal(new_row, expected_row)
    assert torch.equal(new_col, expected_col)


@withCUDA
def test_non_diag_mask_empty(device):
    row = torch.empty(0, dtype=torch.long, device=device)
    col = torch.empty(0, dtype=torch.long, device=device)
    mask = pyg_lib.ops.non_diag_mask(row, col, 3, 4)
    assert mask.tolist() == [False, False, False]

    # Out-of-range diagonals do not contain any elements:
    mask = pyg_lib.ops.non_diag_mask(row, col, 3, 4, k=10)
    assert mask.numel() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Requires CUDA')
def test_non_diag_mask_device_mismatch():
    row = torch.tensor([0], device='cuda')
    col = torch.tensor([1])
    with pytest.raises(RuntimeError, match='same device'):
        pyg_lib.ops.non_diag_mask(row, col, 2, 2)
