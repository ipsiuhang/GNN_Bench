"""Per-dataset HAN metapaths and metapath-graph construction.

Metapaths are taken verbatim from the HGB benchmark
(THUDM/HGB ``NC/benchmark/methods/HAN/utils.py``). Our PyG node-type ordering
matches HGB's exactly, so the numeric metapaths translate 1:1 to the named
edge types below.

Each metapath is a list of *hops*; each hop is ``(edge_type, forward)`` where
``edge_type`` is one of the dataset's stored relation tuples and ``forward``
selects the stored direction (``True``) or its transpose (``False``). Backward
hops are only needed for Freebase, whose stored relations are one-directional.

A metapath's target-to-target adjacency is the chained sparse product of its
hop adjacency matrices (HGB's ``get_meta_path``); the binarised result becomes a
homogeneous graph on the target nodes, one per metapath.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
from torch_geometric.data import HeteroData

# Hop = (edge_type_tuple, forward_bool); Metapath = list[Hop].
METAPATHS: dict[str, list[list[tuple[tuple[str, str, str], bool]]]] = {
    "dblp": [
        # APA
        [(("author", "to", "paper"), True), (("paper", "to", "author"), True)],
        # APTPA
        [(("author", "to", "paper"), True), (("paper", "to", "term"), True),
         (("term", "to", "paper"), True), (("paper", "to", "author"), True)],
        # APVPA  (venue == HGB "conference"; only 20 venues, HGB keeps it)
        [(("author", "to", "paper"), True), (("paper", "to", "venue"), True),
         (("venue", "to", "paper"), True), (("paper", "to", "author"), True)],
    ],
    "acm": [
        # P(cite)P S P
        [(("paper", "cite", "paper"), True), (("paper", "to", "subject"), True),
         (("subject", "to", "paper"), True)],
        # P(ref)P S P
        [(("paper", "ref", "paper"), True), (("paper", "to", "subject"), True),
         (("subject", "to", "paper"), True)],
        # PAP
        [(("paper", "to", "author"), True), (("author", "to", "paper"), True)],
        # PSP
        [(("paper", "to", "subject"), True), (("subject", "to", "paper"), True)],
        # PTP
        [(("paper", "to", "term"), True), (("term", "to", "paper"), True)],
    ],
    "imdb": [
        # MDM
        [(("movie", "to", "director"), True), (("director", "to", "movie"), True)],
        # MAM  (movie->actor relation is named '>actorh')
        [(("movie", ">actorh", "actor"), True), (("actor", "to", "movie"), True)],
        # MKM
        [(("movie", "to", "keyword"), True), (("keyword", "to", "movie"), True)],
    ],
    "freebase": [
        # BBB
        [(("book", "and", "book"), True), (("book", "and", "book"), True)],
        # BFB
        [(("book", "to", "film"), True), (("book", "to", "film"), False)],
        # BLMB : book->location->music->book
        [(("book", "on", "location"), True), (("music", "on", "location"), False),
         (("music", "in", "book"), True)],
        # BPB : book->people->book
        [(("people", "to", "book"), False), (("people", "to", "book"), True)],
        # BPSB : book->people->sports->book
        [(("people", "to", "book"), False), (("people", "to", "sports"), True),
         (("book", "on", "sports"), False)],
        # BOFB : book->organization->film->book
        [(("book", "about", "organization"), True),
         (("organization", "in", "film"), True), (("book", "to", "film"), False)],
        # BBuB : book->business->book
        [(("business", "about", "book"), False), (("business", "about", "book"), True)],
    ],
}


def get_metapaths(name: str) -> list[list[tuple[tuple[str, str, str], bool]]]:
    key = name.lower()
    if key not in METAPATHS:
        raise KeyError(
            f"No HAN metapaths defined for {name!r}; "
            f"known: {sorted(METAPATHS)}"
        )
    return METAPATHS[key]


def _hop_adjacency(
    data: HeteroData, edge_type: tuple[str, str, str], forward: bool
) -> tuple[sp.csr_matrix, str, str]:
    """Sparse adjacency for one hop in the traversed direction.

    Returns ``(A, from_type, to_type)`` where ``A`` has shape
    ``[N_from, N_to]`` in per-type local node indices.
    """
    src_t, _, dst_t = edge_type
    ei = data[edge_type].edge_index.cpu().numpy()
    n_src = data[src_t].num_nodes
    n_dst = data[dst_t].num_nodes
    rows, cols = ei[0], ei[1]
    vals = np.ones(rows.shape[0], dtype=np.float32)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(n_src, n_dst))
    if forward:
        return A, src_t, dst_t
    return A.transpose().tocsr(), dst_t, src_t


def build_metapath_edge_index(
    data: HeteroData,
    target_type: str,
    metapath: list[tuple[tuple[str, str, str], bool]],
) -> torch.Tensor:
    """Build the target-node ``edge_index`` for one metapath.

    Chains the hop adjacency matrices into a ``[N_target, N_target]`` reachability
    matrix, binarises it, and returns ``edge_index`` ``[2, E]`` where row 0 is the
    message source (metapath neighbour) and row 1 the destination target node.
    """
    A = None
    cur_type = target_type
    for edge_type, forward in metapath:
        hop, from_t, to_t = _hop_adjacency(data, edge_type, forward)
        if from_t != cur_type:
            raise ValueError(
                f"metapath hop {edge_type} (forward={forward}) starts at "
                f"{from_t!r} but previous hop ended at {cur_type!r}"
            )
        A = hop if A is None else A.dot(hop)
        cur_type = to_t
    if cur_type != target_type:
        raise ValueError(
            f"metapath does not return to target type {target_type!r} "
            f"(ended at {cur_type!r})"
        )
    A = A.tocoo()
    # Binarise: any positive count is an edge. row reaches col via the metapath;
    # for message passing we aggregate from neighbour (col) into target (row),
    # so source = col, destination = row.
    mask = A.data > 0
    dst = A.row[mask]
    src = A.col[mask]
    return torch.from_numpy(np.vstack([src, dst]).astype(np.int64))
