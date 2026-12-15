from typing import Dict, List, Optional, Tuple, Union

import torch
from torch import Tensor

WITH_INDUCED = True

NodeType = str
RelType = str
EdgeType = Tuple[str, str, str]


def neighbor_sample(
    rowptr: Tensor,
    col: Tensor,
    seed: Tensor,
    num_neighbors: List[int],
    node_time: Optional[Tensor] = None,
    edge_time: Optional[Tensor] = None,
    seed_time: Optional[Tensor] = None,
    edge_weight: Optional[Tensor] = None,
    csc: bool = False,
    replace: bool = False,
    directed: bool = True,
    disjoint: bool = False,
    temporal_strategy: str = 'uniform',
    return_edge_id: bool = True,
) -> Tuple[Tensor, Tensor, Tensor, Optional[Tensor], List[int], List[int]]:
    r"""Recursively samples neighbors from all node indices in :obj:`seed`
    in the graph given by :obj:`(rowptr, col)`.

    .. note::

        For temporal sampling, the :obj:`col` vector needs to be sorted
        according to :obj:`time` within individual neighborhoods since we use
        binary search to find neighbors that fulfill temporal constraints.

    Args:
        rowptr: Compressed source node indices.
        col: Target node indices.
        seed: The seed node indices.
        num_neighbors: The number of neighbors to sample for each node in each
            iteration.
            If an entry is set to :obj:`-1`, all neighbors will be included.
        node_time: Timestamps for the nodes in the graph.
            If set, temporal sampling will be used such that neighbors are
            guaranteed to fulfill temporal constraints, *i.e.* sampled
            nodes have an earlier or equal timestamp than the seed node.
            If used, the :obj:`col` vector needs to be sorted according to time
            within individual neighborhoods.
            Requires :obj:`disjoint=True`.
            Only either :obj:`node_time` or :obj:`edge_time` can be specified.
        edge_time: Timestamps for the edges in the graph.
            If set, temporal sampling will be used such that neighbors are
            guaranteed to fulfill temporal constraints, *i.e.* sampled
            edges have an earlier or equal timestamp than the seed node.
            If used, the :obj:`col` vector needs to be sorted according to time
            within individual neighborhoods.
            Requires :obj:`disjoint=True`.
            Only either :obj:`node_time` or :obj:`edge_time` can be specified.
        seed_time: Optional values to override the timestamp for seed nodes.
            If not set, will use timestamps in :obj:`node_time` as default for
            seed nodes.
            Needs to be specified in case edge-level sampling is used via
            :obj:`edge_time`.
        edge_weight: If given, will perform biased sampling based on the weight
            of each edge.
        csc: If set to :obj:`True`, assumes that the graph is given in CSC
            format :obj:`(colptr, row)`.
        replace: If set to :obj:`True`, will sample with replacement.
        directed: If set to :obj:`False`, will include all edges between all
            sampled nodes. Requires :obj:`disjoint=False`.
        disjoint: If set to :obj:`True` , will create disjoint subgraphs for
            every seed node.
        temporal_strategy: The sampling strategy when using temporal sampling
            (:obj:`"uniform"`, :obj:`"last"`).
        return_edge_id: If set to :obj:`False`, will not return the indices of
            edges of the original graph.

    Returns:
        Row indices, col indices of the returned subtree/subgraph, as well as
        original node indices for all nodes sampled.
        In addition, may return the indices of edges of the original graph.
        Lastly, returns information about the sampled amount of nodes and edges
        per hop. For induced subgraphs, each edge counts towards the first
        hop in which both endpoints are known, including seed-to-seed edges
        in the first hop. Edges remain in adjacency order.
    """
    return torch.ops.pyg.neighbor_sample(
        rowptr,
        col,
        seed,
        num_neighbors,
        node_time,
        edge_time,
        seed_time,
        edge_weight,
        csc,
        replace,
        directed,
        disjoint,
        temporal_strategy,
        return_edge_id,
    )


def hetero_neighbor_sample(
    rowptr_dict: Dict[EdgeType, Tensor],
    col_dict: Dict[EdgeType, Tensor],
    seed_dict: Dict[NodeType, Tensor],
    num_neighbors_dict: Dict[EdgeType, List[int]],
    node_time_dict: Optional[Dict[NodeType, Tensor]] = None,
    edge_time_dict: Optional[Dict[EdgeType, Tensor]] = None,
    seed_time_dict: Optional[Dict[NodeType, Tensor]] = None,
    edge_weight_dict: Optional[Dict[EdgeType, Tensor]] = None,
    csc: bool = False,
    replace: bool = False,
    directed: bool = True,
    disjoint: bool = False,
    temporal_strategy: str = 'uniform',
    return_edge_id: bool = True,
) -> Tuple[
    Dict[EdgeType, Tensor],
    Dict[EdgeType, Tensor],
    Dict[NodeType, Tensor],
    Optional[Dict[EdgeType, Tensor]],
    Dict[NodeType, List[int]],
    Dict[EdgeType, List[int]],
]:
    r"""Recursively samples neighbors from all node indices in :obj:`seed_dict`
    in the heterogeneous graph given by :obj:`(rowptr_dict, col_dict)`.

    .. note ::
        Similar to :meth:`neighbor_sample`, but expects a dictionary of node
        types (:obj:`str`) and  edge types (:obj:`Tuple[str, str, str]`) for
        each non-boolean argument. See :meth:`neighbor_sample` for more
        details.
    """
    src_node_types = {k[0] for k in rowptr_dict.keys()}
    dst_node_types = {k[-1] for k in rowptr_dict.keys()}
    node_types = list(src_node_types | dst_node_types)
    edge_types = list(rowptr_dict.keys())

    TO_REL_TYPE = {key: '__'.join(key) for key in edge_types}
    TO_EDGE_TYPE = {'__'.join(key): key for key in edge_types}

    rowptr_dict = {TO_REL_TYPE[k]: v for k, v in rowptr_dict.items()}
    col_dict = {TO_REL_TYPE[k]: v for k, v in col_dict.items()}
    num_neighbors_dict = {
        TO_REL_TYPE[k]: v for k, v in num_neighbors_dict.items()
    }
    if edge_time_dict is not None:
        edge_time_dict = {TO_REL_TYPE[k]: v for k, v in edge_time_dict.items()}
    if edge_weight_dict is not None:
        edge_weight_dict = {
            TO_REL_TYPE[k]: v for k, v in edge_weight_dict.items()
        }

    out = torch.ops.pyg.hetero_neighbor_sample(
        node_types,
        edge_types,
        rowptr_dict,
        col_dict,
        seed_dict,
        num_neighbors_dict,
        node_time_dict,
        edge_time_dict,
        seed_time_dict,
        edge_weight_dict,
        csc,
        replace,
        directed,
        disjoint,
        temporal_strategy,
        return_edge_id,
    )

    (
        row_dict,
        col_dict,
        node_id_dict,
        edge_id_dict,
        num_nodes_per_hop_dict,
        num_edges_per_hop_dict,
    ) = out

    row_dict = {TO_EDGE_TYPE[k]: v for k, v in row_dict.items()}
    col_dict = {TO_EDGE_TYPE[k]: v for k, v in col_dict.items()}

    if edge_id_dict is not None:
        edge_id_dict = {TO_EDGE_TYPE[k]: v for k, v in edge_id_dict.items()}

    num_edges_per_hop_dict = {
        TO_EDGE_TYPE[k]: v for k, v in num_edges_per_hop_dict.items()
    }

    return (
        row_dict,
        col_dict,
        node_id_dict,
        edge_id_dict,
        num_nodes_per_hop_dict,
        num_edges_per_hop_dict,
    )


def subgraph(
    rowptr: Tensor,
    col: Tensor,
    nodes: Tensor,
    return_edge_id: bool = True,
) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
    r"""Returns the induced subgraph of the graph given by
    :obj:`(rowptr, col)`, containing only the nodes in :obj:`nodes`.

    Args:
        rowptr: Compressed source node indices.
        col: Target node indices.
        nodes: Node indices of the induced subgraph.
        return_edge_id: If set to :obj:`False`, will not
            return the indices of edges of the original graph contained in the
            induced subgraph.

    Returns:
        Compressed source node indices and target node indices of the induced
        subgraph.
        In addition, may return the indices of edges of the original graph.
    """
    return torch.ops.pyg.subgraph(rowptr, col, nodes, return_edge_id)


def random_walk(
    rowptr: Tensor,
    col: Tensor,
    seed: Tensor,
    walk_length: int,
    p: float = 1.0,
    q: float = 1.0,
    return_edge_indices: bool = False,
) -> Union[Tensor, Tuple[Tensor, Tensor]]:
    r"""Samples random walks of length :obj:`walk_length` from all node
    indices in :obj:`seed` in the graph given by :obj:`(rowptr, col)`, as
    described in the `"node2vec: Scalable Feature Learning for Networks"
    <https://arxiv.org/abs/1607.00653>`_ paper.

    Args:
        rowptr: Compressed source node indices.
        col: Target node indices.
        seed: Seed node indices from where random walks start.
        walk_length: The walk length of a random walk.
        p: Return parameter. Smaller values favor immediate returns.
        q: Control parameter to interpolate between breadth-first strategy and
            depth-first strategy.
        return_edge_indices: If set, also return the CSR positions of the
            traversed edges, using :obj:`-1` for steps at isolated nodes.

    Returns:
        A tensor of shape :obj:`[seed.size(0), walk_length + 1]`, holding the
        node indices of each walk. With :obj:`return_edge_indices=True`,
        returns a pair of node indices and edge indices, the latter of shape
        :obj:`[seed.size(0), walk_length]`.
    """
    if return_edge_indices:
        return torch.ops.pyg.random_walk_with_edges(
            rowptr,
            col,
            seed,
            walk_length,
            p,
            q,
        )
    return torch.ops.pyg.random_walk(rowptr, col, seed, walk_length, p, q)


def relabel(col: Tensor, idx: Tensor) -> Tuple[Tensor, Tensor]:
    r"""Maps global indices in :obj:`col` to local node indices on CPU.

    Returns the relabeled columns and the global node IDs, starting with
    :obj:`idx` followed by new nodes in order of first occurrence.
    """
    return torch.ops.pyg.relabel(col, idx)


def relabel_one_hop(
    rowptr: Tensor,
    col: Tensor,
    value: Optional[Tensor],
    idx: Tensor,
    bipartite: bool = True,
) -> Tuple[Tensor, Tensor, Optional[Tensor], Tensor]:
    r"""Selects the CSR rows in :obj:`idx` and relabels their neighbors on CPU.

    Returns the new row pointer, local column indices, optional edge values,
    and global node IDs starting with :obj:`idx`. Edges retain their original
    order within each row. If :obj:`bipartite=False`, new nodes receive empty
    rows in the output.
    """
    return torch.ops.pyg.relabel_one_hop(rowptr, col, value, idx, bipartite)


def sample_adj(
    rowptr: Tensor,
    col: Tensor,
    idx: Tensor,
    num_neighbors: int,
    replace: bool = False,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    r"""Samples (at most) :obj:`num_neighbors` neighbors for each node in
    :obj:`idx` from the graph given by :obj:`(rowptr, col)`.

    Args:
        rowptr: Compressed source node indices.
        col: Target node indices.
        idx: The node indices to sample neighbors for.
        num_neighbors: The number of neighbors to sample for each node.
            If set to :obj:`-1`, all neighbors will be included.
        replace: If set to :obj:`True`, will sample with replacement.

    Returns:
        The sampled adjacency matrix :obj:`(rowptr, col)` in local indices
        (with :obj:`idx.numel()` rows), the global node indices :obj:`n_id` of
        the sampled nodes (starting with :obj:`idx`), and the edge indices
        :obj:`e_id` of the sampled edges.
    """
    return torch.ops.pyg.sample_adj(rowptr, col, idx, num_neighbors, replace)


def ego_k_hop_sample_adj(
    rowptr: Tensor,
    col: Tensor,
    idx: Tensor,
    depth: int,
    num_neighbors: int,
    replace: bool = False,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    r"""Samples a :obj:`depth`-hop ego-network around each node in
    :obj:`idx` from the graph given by :obj:`(rowptr, col)`, as described in
    the `"Decoupling the Depth and Scope of Graph Neural Networks"
    <https://arxiv.org/abs/2201.07858>`_ paper.
    Each ego-network is given by the subgraph induced by its sampled nodes.

    Args:
        rowptr: Compressed source node indices.
        col: Target node indices.
        idx: The root node indices of ego-networks.
        depth: The number of hops to sample.
        num_neighbors: The number of neighbors to sample for each node in
            each hop. If set to :obj:`-1`, all neighbors will be included.
        replace: If set to :obj:`True`, will sample with replacement.

    Returns:
        The block-diagonal adjacency matrix :obj:`(rowptr, col)` of all
        ego-networks in local indices, the global node indices :obj:`n_id`,
        the edge indices :obj:`e_id`, the node pointer :obj:`ptr` of each
        ego-network, and the (local) index :obj:`root_n_id` of each root node.
    """
    return torch.ops.pyg.ego_k_hop_sample_adj(
        rowptr,
        col,
        idx,
        depth,
        num_neighbors,
        replace,
    )


def hgt_sample(
    colptr_dict: Dict[RelType, Tensor],
    row_dict: Dict[RelType, Tensor],
    input_node_dict: Dict[NodeType, Tensor],
    num_samples_dict: Dict[NodeType, List[int]],
    num_hops: int,
) -> Tuple[
    Dict[NodeType, Tensor],
    Dict[RelType, Tensor],
    Dict[RelType, Tensor],
    Dict[RelType, Tensor],
]:
    r"""Performs heterogeneous mini-batch sampling as described in the
    `"Heterogeneous Graph Transformer" <https://arxiv.org/abs/2003.01332>`_
    paper.

    Args:
        colptr_dict: Compressed target node indices for each relation type
            (in the form :obj:`"src__rel__dst"`).
        row_dict: Source node indices for each relation type.
        input_node_dict: The input node indices for each node type.
        num_samples_dict: The number of nodes to sample in each hop for each
            node type.
        num_hops: The number of hops to sample.

    Returns:
        The sampled node indices for each node type, and the (local) source
        node indices, (local) target node indices and edge indices of sampled
        edges for each relation type.
    """
    return torch.ops.pyg.hgt_sample(
        colptr_dict,
        row_dict,
        input_node_dict,
        num_samples_dict,
        num_hops,
    )


__all__ = [
    'neighbor_sample',
    'hetero_neighbor_sample',
    'subgraph',
    'random_walk',
    'relabel',
    'relabel_one_hop',
    'sample_adj',
    'ego_k_hop_sample_adj',
    'hgt_sample',
]
