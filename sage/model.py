"""Hamilton 2017 GraphSAGE with variable depth and a linear classifier head.

Architecture (parallel to ``gcn.model.GCN`` and ``gat.model.GAT``):
  ``num_layers`` ``SAGEConv`` layers each producing width
  ``hidden_dim`` with ReLU between them and feature dropout applied
  to input + inter-layer. A single ``nn.Linear(hidden_dim, out_dim)``
  classifier head provides the readout, matching the GCN/GAT template
  so the comparison isolates ``GCNConv`` vs ``GATConv`` vs ``SAGEConv``.

Conventions:
  * PyG ``SAGEConv`` (Hamilton et al. 2017), with explicit ``aggr``
    parameter (``mean`` or ``max``; ``lstm`` excluded from sweep).
  * Feature dropout only (SAGE has no attention dropout analogue).
  * ReLU activation (matches GCN; original paper uses ReLU/sigmoid).
  * NO residual connections (canonical SAGE).
  * ``normalize=False``, ``root_weight=True``, ``project=False``
    (PyG defaults; matches canonical Hamilton 2017 formulation).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


class SAGE(nn.Module):
    """Stacked GraphSAGE encoder with a linear classifier head.

    Args:
        in_dim: input feature dimensionality.
        hidden_dim: per-layer output width.
        out_dim: number of output logits per node (= num_classes for CE,
            = 1 for binary BCE).
        num_layers: number of SAGE layers (>= 1).
        aggr: neighbor aggregator. One of ``"mean"``, ``"max"``.
        dropout: applied to (a) input features and (b) features between
            layers.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        *,
        num_layers: int,
        aggr: str,
        dropout: float,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        if aggr not in {"mean", "max"}:
            raise ValueError(f"aggr must be 'mean' or 'max', got {aggr!r}")
        self.num_layers = num_layers
        self.aggr = aggr
        self.dropout = dropout

        convs: list[nn.Module] = []
        convs.append(SAGEConv(in_dim, hidden_dim, aggr=aggr))
        for _ in range(num_layers - 1):
            convs.append(SAGEConv(hidden_dim, hidden_dim, aggr=aggr))
        self.convs = nn.ModuleList(convs)
        self.head = nn.Linear(hidden_dim, out_dim)

    def reset_parameters(self) -> None:
        for c in self.convs:
            c.reset_parameters()
        self.head.reset_parameters()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        # Input dropout (parallel to GCN/GAT convention).
        x = F.dropout(x, p=self.dropout, training=self.training)
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.head(x)
