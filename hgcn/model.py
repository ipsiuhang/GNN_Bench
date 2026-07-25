"""HGB-style GCN: per-type input projection + a vanilla GCN encoder.

This is the "GCN with proper inputs" baseline from Lv et al. (KDD 2021): the
heterogeneous graph is flattened to one merged adjacency, each node type's
features are projected to a common width by :class:`InputProjection`, and a
standard Kipf GCN runs on the union graph. Edge types are ignored (that is the
point of the baseline; ``rgcn`` / ``shgn`` use them).

``forward`` returns logits for ALL nodes ``[N, out_dim]``; the caller slices
the contiguous target-type block.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

from gnn_bench.hetero import InputProjection


class HGCN(nn.Module):
    def __init__(
        self,
        in_dims: list[int],
        featureless: list[bool],
        hidden_dim: int,
        out_dim: int,
        *,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        self.dropout = dropout
        self.input_proj = InputProjection(in_dims, featureless, hidden_dim)
        self.convs = nn.ModuleList(
            GCNConv(hidden_dim, hidden_dim) for _ in range(num_layers)
        )
        self.head = nn.Linear(hidden_dim, out_dim)

    def reset_parameters(self) -> None:
        self.input_proj.reset_parameters()
        for c in self.convs:
            c.reset_parameters()
        self.head.reset_parameters()

    def forward(
        self, features_list: list[torch.Tensor], edge_index: torch.Tensor
    ) -> torch.Tensor:
        x = self.input_proj(features_list)
        x = F.dropout(x, p=self.dropout, training=self.training)
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.head(x)
