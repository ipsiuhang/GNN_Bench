"""Veličković 2018 GAT with variable depth and a linear classifier head.

Architecture (parallel to ``gcn.model.GCN``):
  ``num_layers`` ``GATConv`` layers each producing total post-concat
  width = ``hidden_dim`` (so per-head dim = ``hidden_dim // heads``),
  with ELU between them and dropout applied to both node features
  (input + inter-layer) and to attention coefficients (via
  ``GATConv(dropout=...)``). A single ``nn.Linear(hidden_dim, out_dim)``
  classifier head provides the readout, matching the GCN template so
  the comparison isolates ``GCNConv`` vs ``GATConv``.

Conventions:
  * ``GATConv`` v1 (Veličković et al. 2018), NOT ``GATv2Conv``.
  * Attention dropout is TIED to feature dropout (single ``dropout``
    knob), matching the original paper convention.
  * Total post-concat width ``hidden_dim`` is held invariant across
    ``heads`` choices, so the per-layer activation size is comparable
    across all (hidden_dim, heads) cells in the search grid.
  * NO residual connections (canonical GAT).
  * ELU activation (canonical GAT), in contrast to ReLU in GCN.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class GAT(nn.Module):
    """Stacked GAT encoder with a linear classifier head.

    Args:
        in_dim: input feature dimensionality.
        hidden_dim: TOTAL post-concat width per layer. Per-head channel
            count is ``hidden_dim // heads``. Must be divisible by
            ``heads``.
        out_dim: number of output logits per node (= num_classes for CE,
            = 1 for binary BCE).
        num_layers: number of GAT layers (>= 1).
        heads: number of attention heads per layer.
        dropout: applied to (a) input features, (b) features between
            layers, AND (c) attention coefficients inside each
            ``GATConv`` (Veličković 2018 convention).
        add_self_loops: passed to GATConv (default True).
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        *,
        num_layers: int,
        heads: int,
        dropout: float,
        add_self_loops: bool = True,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        if heads < 1:
            raise ValueError(f"heads must be >= 1, got {heads}")
        if hidden_dim % heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by heads "
                f"({heads}) so per-head dim is integral and total "
                f"post-concat width is exactly hidden_dim."
            )
        self.num_layers = num_layers
        self.heads = heads
        self.dropout = dropout
        per_head = hidden_dim // heads

        convs: list[nn.Module] = []
        # First layer: in_dim -> heads * per_head = hidden_dim
        convs.append(GATConv(
            in_dim, per_head,
            heads=heads, concat=True, dropout=dropout,
            add_self_loops=add_self_loops,
        ))
        # Remaining layers: hidden_dim -> heads * per_head = hidden_dim
        for _ in range(num_layers - 1):
            convs.append(GATConv(
                hidden_dim, per_head,
                heads=heads, concat=True, dropout=dropout,
                add_self_loops=add_self_loops,
            ))
        self.convs = nn.ModuleList(convs)
        self.head = nn.Linear(hidden_dim, out_dim)

    def reset_parameters(self) -> None:
        for c in self.convs:
            c.reset_parameters()
        self.head.reset_parameters()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        # Input dropout (parallel to GCN's input-dropout convention).
        x = F.dropout(x, p=self.dropout, training=self.training)
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.head(x)
