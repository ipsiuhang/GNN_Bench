"""HAN model: metapath-specific GAT + semantic attention.

Ported from the HGB / DGL HAN reference to PyG. The target nodes carry features
(projected by :class:`InputProjection`, which also handles a featureless target
such as Freebase ``book`` via an embedding). Each HAN layer runs one
``GATConv`` per metapath graph and fuses the per-metapath embeddings with a
learned semantic attention. ``forward`` returns target-node logits
``[N_target, out_dim]``.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

from gnn_bench.hetero import InputProjection


class SemanticAttention(nn.Module):
    """Learned attention over metapaths (HAN Eq. 9-11)."""

    def __init__(self, in_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1, bias=False),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: [N, M, D].  w: [M] semantic weights shared across nodes.
        w = self.project(z).mean(dim=0)                # [M, 1]
        beta = torch.softmax(w, dim=0)                 # [M, 1]
        beta = beta.unsqueeze(0)                       # [1, M, 1]
        return (beta * z).sum(dim=1)                   # [N, D]


class HANLayer(nn.Module):
    def __init__(
        self,
        num_metapaths: int,
        in_dim: int,
        out_dim: int,
        heads: int,
        dropout: float,
        semantic_hidden: int = 128,
    ) -> None:
        super().__init__()
        self.gats = nn.ModuleList(
            GATConv(in_dim, out_dim, heads=heads, dropout=dropout, concat=True)
            for _ in range(num_metapaths)
        )
        self.semantic = SemanticAttention(out_dim * heads, semantic_hidden)

    def reset_parameters(self) -> None:
        for g in self.gats:
            g.reset_parameters()

    def forward(
        self, x: torch.Tensor, metapath_edge_indices: list[torch.Tensor]
    ) -> torch.Tensor:
        embeddings = []
        for gat, edge_index in zip(self.gats, metapath_edge_indices):
            embeddings.append(F.elu(gat(x, edge_index)))   # [N, out*heads]
        z = torch.stack(embeddings, dim=1)                 # [N, M, out*heads]
        return self.semantic(z)                            # [N, out*heads]


class HAN(nn.Module):
    def __init__(
        self,
        target_in_dim: int,
        target_featureless: bool,
        num_metapaths: int,
        hidden_dim: int,
        out_dim: int,
        *,
        num_layers: int,
        heads: int,
        dropout: float,
        semantic_hidden: int = 128,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        self.dropout = dropout
        self.input_proj = InputProjection(
            [target_in_dim], [target_featureless], hidden_dim
        )
        self.layers = nn.ModuleList()
        self.layers.append(
            HANLayer(num_metapaths, hidden_dim, hidden_dim, heads, dropout,
                     semantic_hidden)
        )
        for _ in range(num_layers - 1):
            self.layers.append(
                HANLayer(num_metapaths, hidden_dim * heads, hidden_dim, heads,
                         dropout, semantic_hidden)
            )
        self.head = nn.Linear(hidden_dim * heads, out_dim)

    def reset_parameters(self) -> None:
        self.input_proj.reset_parameters()
        for layer in self.layers:
            layer.reset_parameters()
        self.head.reset_parameters()

    def forward(
        self,
        target_features: torch.Tensor,
        metapath_edge_indices: list[torch.Tensor],
    ) -> torch.Tensor:
        x = self.input_proj([target_features])             # [N_target, hidden]
        x = F.dropout(x, p=self.dropout, training=self.training)
        for layer in self.layers:
            x = layer(x, metapath_edge_indices)
        return self.head(x)
