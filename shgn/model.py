"""Simple-HGN ("original" variant) for HGB node classification.

Faithful port of the Simple-HGN layer from Lv et al. (KDD 2021), Eqs. 7-15,
adapted to the GNN_Bench HGB homogeneous view. Only the paper-faithful
"original" variant is kept (the HGN research zoo of typed-head / gated /
top-k variants is dropped).

Pipeline: per-type :class:`InputProjection` -> a stack of :class:`SimpleHGNConv`
layers operating on the merged graph with ``edge_type`` embeddings folded into
the GAT attention -> L2-normalised output (Eq. 15).

``forward`` returns logits for ALL nodes ``[N, out_dim]``; the caller slices
the contiguous target-type block.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops, softmax

from gnn_bench.hetero import InputProjection


class SimpleHGNConv(MessagePassing):
    """Single Simple-HGN layer (paper Eqs. 7-15, "original" variant).

    Edge-type embeddings enter the attention logit (Eq. 7), attention is mixed
    with the previous layer's pre-softmax logits via ``beta`` (Eq. 10/11), and a
    pre-activation node residual (Eq. 8/9) is added before ELU.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_edge_types: int,          # excludes the self-loop type
        edge_emb_dim: int,
        heads: int = 8,
        beta: float = 0.05,
        attn_dropout: float = 0.5,
        feat_dropout: float = 0.0,
        negative_slope: float = 0.05,
        residual: bool = True,
        concat: bool = True,
    ) -> None:
        super().__init__(aggr="add", node_dim=0)
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.heads = heads
        self.beta = beta
        self.concat = concat
        self.residual = residual

        T1 = num_edge_types + 1                   # +1 for the self-loop type
        self.self_loop_type_id = num_edge_types
        Hd = heads * out_dim

        self.W = nn.Linear(in_dim, Hd, bias=False)
        self.edge_emb = nn.Embedding(T1, edge_emb_dim)
        self.W_r = nn.Linear(edge_emb_dim, Hd, bias=False)
        self.a = nn.Parameter(torch.empty(1, heads, 3 * out_dim))
        self.res_fc = nn.Linear(in_dim, Hd, bias=False) if residual else None

        self.leaky = nn.LeakyReLU(negative_slope)
        self.attn_drop = nn.Dropout(attn_dropout)
        self.feat_drop = nn.Dropout(feat_dropout)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.W_r.weight)
        nn.init.xavier_uniform_(self.edge_emb.weight)
        nn.init.xavier_uniform_(self.a)
        if self.res_fc is not None:
            nn.init.xavier_uniform_(self.res_fc.weight)

    def forward(self, x, edge_index, edge_type, prev_logits=None):
        """x: [N, in_dim]; edge_index: [2, E]; edge_type: [E].

        Returns ``(out, e)`` where ``e`` is the pre-softmax attention logits for
        the next layer's residual mixing.
        """
        N = x.size(0)
        x_in = x
        x = self.feat_drop(x)

        # Self-loops use a dedicated edge type (Eq. 7 with r_self).
        E_orig = edge_index.size(1)
        edge_index, _ = add_self_loops(edge_index, num_nodes=N)
        n_self = edge_index.size(1) - E_orig
        if n_self > 0:
            sl = torch.full(
                (n_self,), self.self_loop_type_id,
                dtype=edge_type.dtype, device=edge_type.device,
            )
            edge_type = torch.cat([edge_type, sl], dim=0)

        H, d = self.heads, self.out_dim
        src_idx, dst_idx = edge_index[0], edge_index[1]

        Wh = self.W(x).view(N, H, d)
        r = self.W_r(self.edge_emb(edge_type)).view(-1, H, d)
        cat = torch.cat([Wh[src_idx], Wh[dst_idx], r], dim=-1)       # [E, H, 3d]
        e = self.leaky((cat * self.a).sum(dim=-1))                  # [E, H]
        v_e = Wh[src_idx]                                           # [E, H, d]

        if prev_logits is not None and prev_logits.shape == e.shape:
            e = (1 - self.beta) * e + self.beta * prev_logits       # Eq. 10/11
        alpha = softmax(e, dst_idx, num_nodes=N)                    # [E, H]
        alpha = self.attn_drop(alpha)
        msg = v_e * alpha.unsqueeze(-1)                             # [E, H, d]
        out = msg.new_zeros((N, H, d)).index_add_(0, dst_idx, msg)

        if self.res_fc is not None:                                 # Eq. 8/9
            out = out + self.res_fc(x_in).view(N, H, d)

        out = out.reshape(N, H * d) if self.concat else out.mean(dim=1)  # Eq. 14
        out = F.elu(out)
        return out, e


class SHGN(nn.Module):
    def __init__(
        self,
        in_dims: list[int],
        featureless: list[bool],
        num_edge_types: int,
        hidden_dim: int,
        out_dim: int,
        *,
        num_layers: int,
        heads: int,
        edge_emb_dim: int,
        beta: float,
        dropout: float,
        feat_drop: float = 0.0,
        negative_slope: float = 0.05,
        residual: bool = True,
        l2_norm: bool = True,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        self.l2_norm = l2_norm
        self.input_proj = InputProjection(in_dims, featureless, hidden_dim)

        common = dict(
            num_edge_types=num_edge_types, edge_emb_dim=edge_emb_dim,
            heads=heads, beta=beta, attn_dropout=dropout,
            feat_dropout=feat_drop, negative_slope=negative_slope,
            residual=residual,
        )
        self.convs = nn.ModuleList()
        if num_layers == 1:
            self.convs.append(
                SimpleHGNConv(hidden_dim, out_dim, concat=False, **common)
            )
        else:
            self.convs.append(
                SimpleHGNConv(hidden_dim, hidden_dim, concat=True, **common)
            )
            for _ in range(num_layers - 2):
                self.convs.append(
                    SimpleHGNConv(hidden_dim * heads, hidden_dim, concat=True,
                                  **common)
                )
            self.convs.append(
                SimpleHGNConv(hidden_dim * heads, out_dim, concat=False, **common)
            )

    def reset_parameters(self) -> None:
        self.input_proj.reset_parameters()
        for c in self.convs:
            c.reset_parameters()

    def forward(
        self,
        features_list: list[torch.Tensor],
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
    ) -> torch.Tensor:
        x = self.input_proj(features_list)
        prev_logits = None
        for conv in self.convs:
            x, prev_logits = conv(x, edge_index, edge_type, prev_logits)
        if self.l2_norm:
            x = F.normalize(x, p=2, dim=-1)                         # Eq. 15
        return x
