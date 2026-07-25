"""HGB-style GAT: per-type input projection + a GAT encoder.

This is the "GAT with proper inputs" baseline from Lv et al. (KDD 2021),
ported from the HGN reference ``src/models/gat.py``. The heterogeneous graph is
flattened to one merged adjacency, each node type's features are projected to a
common width by :class:`InputProjection`, and a standard multi-head GAT runs on
the union graph (edge / node types ignored).

Following the reference, the final ``GATConv`` emits ``out_dim`` directly
(head-averaged), so there is no separate linear head.

``forward`` returns logits for ALL nodes ``[N, out_dim]``; the caller slices
the contiguous target-type block.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

from gnn_bench.hetero import InputProjection


class HGAT(nn.Module):
    def __init__(
        self,
        in_dims: list[int],
        featureless: list[bool],
        hidden_dim: int,
        out_dim: int,
        *,
        num_layers: int,
        heads: int,
        dropout: float,
        negative_slope: float = 0.05,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        self.dropout = dropout
        self.input_proj = InputProjection(in_dims, featureless, hidden_dim)
        self.convs = nn.ModuleList()
        if num_layers == 1:
            self.convs.append(
                GATConv(hidden_dim, out_dim, heads=heads, concat=False,
                        negative_slope=negative_slope, dropout=dropout)
            )
        else:
            self.convs.append(
                GATConv(hidden_dim, hidden_dim, heads=heads, concat=True,
                        negative_slope=negative_slope, dropout=dropout)
            )
            for _ in range(num_layers - 2):
                self.convs.append(
                    GATConv(hidden_dim * heads, hidden_dim, heads=heads,
                            concat=True, negative_slope=negative_slope,
                            dropout=dropout)
                )
            self.convs.append(
                GATConv(hidden_dim * heads, out_dim, heads=heads, concat=False,
                        negative_slope=negative_slope, dropout=dropout)
            )

    def reset_parameters(self) -> None:
        self.input_proj.reset_parameters()
        for c in self.convs:
            c.reset_parameters()

    def forward(
        self, features_list: list[torch.Tensor], edge_index: torch.Tensor
    ) -> torch.Tensor:
        x = self.input_proj(features_list)
        for i, conv in enumerate(self.convs):
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.elu(x)
        return x
