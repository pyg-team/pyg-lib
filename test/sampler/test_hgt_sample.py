import pytest
import torch

import pyg_lib


def hetero_graph():
    # 'paper' -> 'author' ('writes') and 'paper' -> 'paper' ('cites'), in CSC
    # format (i.e., grouped by destination node):
    num_papers, num_authors = 8, 4
    g = torch.Generator().manual_seed(12345)
    edges = {
        'paper__writes__author': torch.stack(
            [
                torch.randint(num_papers, (20,), generator=g),
                torch.randint(num_authors, (20,), generator=g),
            ],
        ),
        'paper__cites__paper': torch.stack(
            [
                torch.randint(num_papers, (30,), generator=g),
                torch.randint(num_papers, (30,), generator=g),
            ],
        ),
    }
    num_dst = {
        'paper__writes__author': num_authors,
        'paper__cites__paper': num_papers,
    }

    colptr_dict, row_dict = {}, {}
    for rel, (row, col) in edges.items():
        perm = (col * num_papers + row).argsort()
        row, col = row[perm], col[perm]
        colptr_dict[rel] = torch._convert_indices_from_coo_to_csr(
            col,
            num_dst[rel],
        )
        row_dict[rel] = row
    return colptr_dict, row_dict


@pytest.mark.parametrize('num_hops', [0, 1, 2])
def test_hgt_sample(num_hops):
    colptr_dict, row_dict = hetero_graph()
    input_node_dict = {'author': torch.tensor([1, 3])}
    num_samples_dict = {'paper': [3, 2], 'author': [1, 1]}

    node_dict, row_out, col_out, edge_out = pyg_lib.sampler.hgt_sample(
        colptr_dict,
        row_dict,
        input_node_dict,
        num_samples_dict,
        num_hops,
    )

    assert node_dict['author'][:2].tolist() == [1, 3]
    if num_hops == 0:
        assert 'paper' not in node_dict
    for nodes in node_dict.values():
        assert nodes.unique().numel() == nodes.numel()
    num_papers = node_dict['paper'].numel() if 'paper' in node_dict else 0
    assert num_papers <= sum(num_samples_dict['paper'][:num_hops])

    for rel in colptr_dict.keys():
        src, _, dst = rel.split('__')
        row, col, edge = row_out[rel], col_out[rel], edge_out[rel]
        assert row.numel() == col.numel() == edge.numel()
        if row.numel() == 0:
            continue
        # Sampled edges exist in the original graph and connect sampled nodes:
        assert torch.equal(node_dict[src][row], row_dict[rel][edge])
        colptr = colptr_dict[rel]
        dst_nodes = node_dict[dst][col]
        assert (
            (edge >= colptr[dst_nodes]) & (edge < colptr[dst_nodes + 1])
        ).all()


def test_hgt_sample_induced_subgraph():
    colptr_dict, row_dict = hetero_graph()
    # Sampling more papers than available takes the full budget, i.e., all
    # papers that write any of the input authors:
    node_dict, row_out, col_out, edge_out = pyg_lib.sampler.hgt_sample(
        colptr_dict,
        row_dict,
        {'author': torch.arange(4)},
        {
            'paper': [100],
            'author': [0],
        },
        1,
    )
    writes, cites = 'paper__writes__author', 'paper__cites__paper'
    papers = node_dict['paper']
    assert papers.sort()[0].tolist() == row_dict[writes].unique().tolist()

    # All edges among sampled nodes are included (as all degrees are < 50):
    assert edge_out[writes].sort()[0].tolist() == list(range(20))
    dst = torch.arange(8).repeat_interleave(colptr_dict[cites].diff())
    mask = torch.isin(row_dict[cites], papers) & torch.isin(dst, papers)
    assert (
        edge_out[cites].sort()[0].tolist() == mask.nonzero().view(-1).tolist()
    )


def test_hgt_sample_invalid():
    colptr_dict, row_dict = hetero_graph()
    with pytest.raises(RuntimeError, match="missing node type 'author'"):
        pyg_lib.sampler.hgt_sample(
            colptr_dict,
            row_dict,
            {'paper': torch.tensor([0])},
            {'paper': [1]},
            1,
        )
    with pytest.raises(RuntimeError, match="at least 'num_hops' entries"):
        pyg_lib.sampler.hgt_sample(
            colptr_dict,
            row_dict,
            {'paper': torch.tensor([0])},
            {
                'paper': [1],
                'author': [1],
            },
            2,
        )
    with pytest.raises(RuntimeError, match='Invalid relation type'):
        pyg_lib.sampler.hgt_sample(
            {'paper_author': colptr_dict['paper__cites__paper']},
            {'paper_author': row_dict['paper__cites__paper']},
            {'paper': torch.tensor([0])},
            {'paper': [1]},
            1,
        )


@pytest.mark.parametrize(
    'colptr, row, seed, error',
    [
        ([0, 1], [0], torch.empty(1, device='meta', dtype=torch.long), 'CPU'),
        ([0, 1], [0], torch.tensor([1]), 'out of bounds'),
        ([0, 1], [1], torch.tensor([0]), 'out of bounds'),
        ([0, 2], [0], torch.tensor([0]), 'Invalid colptr'),
    ],
)
def test_hgt_sample_invalid_inputs(colptr, row, seed, error):
    with pytest.raises(RuntimeError, match=error):
        pyg_lib.sampler.hgt_sample(
            {'a__r__a': torch.tensor(colptr)},
            {'a__r__a': torch.tensor(row)},
            {'a': seed},
            {'a': [1]},
            1,
        )
