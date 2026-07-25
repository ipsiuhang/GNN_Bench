"""R-GCN: per-type input projection + a relational GCN encoder.

Relational GCN (Schlichtkrull et al., ESWC 2018) on the HGB homogeneous view.
Each node type's features are projected to a common width by
:class:`InputProjection`, then :class:`~torch_geometric.nn.RGCNConv` layers run
on the merged graph with per-relation weights (basis-decomposed via
``num_bases``). ``RGCNConv`` carries its own root (self-loop) transform.

``forward`` returns logits for ALL nodes ``[N, out_dim]``; the caller slices
the contiguous target-type block.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv

from gnn_bench.hetero import InputProjection


class RGCN(nn.Module):
    def __init__(
        self,
        in_dims: list[int],
        featureless: list[bool],
        num_relations: int,
        hidden_dim: int,
        out_dim: int,
        *,
        num_layers: int,
        num_bases: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        self.dropout = dropout
        self.input_proj = InputProjection(in_dims, featureless, hidden_dim)
        self.convs = nn.ModuleList(
            RGCNConv(hidden_dim, hidden_dim, num_relations, num_bases=num_bases)
            for _ in range(num_layers)
        )
        self.head = nn.Linear(hidden_dim, out_dim)

    def reset_parameters(self) -> None:
        self.input_proj.reset_parameters()
        for c in self.convs:
            c.reset_parameters()
        self.head.reset_parameters()

    def forward(
        self,
        features_list: list[torch.Tensor],
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
    ) -> torch.Tensor:
        x = self.input_proj(features_list)
        x = F.dropout(x, p=self.dropout, training=self.training)
        for conv in self.convs:
            x = conv(x, edge_index, edge_type)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.head(x)
