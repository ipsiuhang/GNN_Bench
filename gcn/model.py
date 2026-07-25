"""Vanilla Kipf 2017 GCN with variable depth and a linear classifier head.

Architecture:
  ``num_layers`` GCNConv layers all map to ``hidden_dim`` (ReLU + dropout
  between them, input dropout up front), followed by a single
  ``nn.Linear(hidden_dim, out_dim)`` classifier head with no activation.

The linear head means ``hidden_dim`` is meaningful for every choice of
``num_layers`` (including ``num_layers == 1``); the conv stack is a pure
representation learner and the head is the readout. This matches the
standard "encoder + linear classifier" convention used across Kipf 2017,
Pei 2020 (geom-gcn), Lim 2021 (non-homophilous), and Platonov 2023.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class GCN(nn.Module):
    """Stacked GCN encoder with a linear classifier head.

    Args:
        in_dim: input feature dimensionality.
        hidden_dim: hidden width used by every GCNConv layer AND the
            input dim of the linear head. Always meaningful (including
            when ``num_layers == 1``).
        out_dim: number of output logits per node (= num_classes for CE,
            = 1 for binary BCE).
        num_layers: number of GCNConv layers (>= 1). All convs output
            ``hidden_dim``; the final readout is a separate
            ``nn.Linear(hidden_dim, out_dim)``.
        dropout: applied to input features and between conv layers, and
            between the final conv and the linear head.
        add_self_loops: passed to GCNConv (default True, matches Kipf).
        normalize: passed to GCNConv (default True, matches Kipf).
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        *,
        num_layers: int,
        dropout: float,
        add_self_loops: bool = True,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        self.num_layers = num_layers
        self.dropout = dropout

        convs: list[nn.Module] = []
        convs.append(GCNConv(in_dim, hidden_dim,
                             add_self_loops=add_self_loops, normalize=normalize))
        for _ in range(num_layers - 1):
            convs.append(GCNConv(hidden_dim, hidden_dim,
                                 add_self_loops=add_self_loops, normalize=normalize))
        self.convs = nn.ModuleList(convs)
        self.head = nn.Linear(hidden_dim, out_dim)

    def reset_parameters(self) -> None:
        for c in self.convs:
            c.reset_parameters()
        self.head.reset_parameters()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        # Input dropout (Kipf convention).
        x = F.dropout(x, p=self.dropout, training=self.training)
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.head(x)
