"""Shared per-node-type input projection for HGB-style heterogeneous models.

The HGB protocol (Lv et al., KDD 2021) aligns differently-sized per-type
feature vectors into one common hidden width with a SEPARATE linear map per
node type (the model's ``fc_list``), then concatenates the results into a
single ``[N, hidden]`` matrix that ordinary homogeneous convs consume.

This module factors that projection out so every HGB-style model
(``hgcn``, ``hgat``, ``rgcn``, ``shgn``) shares one implementation:

  * node types WITH real features  -> ``nn.Linear(in_dim, hidden)``
  * node types WITHOUT features     -> ``nn.Embedding(num_nodes, hidden)``

For featureless types the ``HomoView`` supplies a sparse identity as the
"feature" matrix; a ``Linear`` applied to that identity is mathematically a
learnable embedding table, so we use ``nn.Embedding`` directly to avoid ever
materialising the dense ``n x n`` identity (critical for Freebase, ~180k
featureless nodes).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class InputProjection(nn.Module):
    """Project a per-type feature list to one ``[N, hidden]`` matrix.

    Args:
        in_dims: per-type input dimensionality (``HomoView.in_dims``). For a
            featureless type this equals the type's node count (the identity
            is ``[n, n]``).
        featureless: per-type flag (``HomoView.featureless``); ``True`` selects
            the embedding path.
        hidden_dim: common output width.

    The module order matches the node-type order of the ``HomoView``, so the
    concatenated output aligns with ``HomoView`` global node indices.
    """

    def __init__(
        self,
        in_dims: list[int],
        featureless: list[bool],
        hidden_dim: int,
    ) -> None:
        super().__init__()
        if len(in_dims) != len(featureless):
            raise ValueError("in_dims and featureless must have equal length")
        self.hidden_dim = hidden_dim
        self.featureless = list(featureless)
        mods: list[nn.Module] = []
        for dim, is_fl in zip(in_dims, featureless):
            if is_fl:
                # dim == num_nodes for an identity "feature" matrix.
                mods.append(nn.Embedding(dim, hidden_dim))
            else:
                mods.append(nn.Linear(dim, hidden_dim))
        self.projections = nn.ModuleList(mods)

    def reset_parameters(self) -> None:
        for m in self.projections:
            if isinstance(m, nn.Linear):
                m.reset_parameters()
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight)

    def forward(self, features_list: list[torch.Tensor]) -> torch.Tensor:
        """Return the concatenated ``[N, hidden]`` projection.

        ``features_list[i]`` for a real type is its dense ``[n_i, in_dim_i]``
        feature matrix; for a featureless type it is the sparse identity and is
        ignored in favour of the embedding table (rows already in node order).
        """
        if len(features_list) != len(self.projections):
            raise ValueError(
                f"expected {len(self.projections)} feature blocks, "
                f"got {len(features_list)}"
            )
        out: list[torch.Tensor] = []
        for feat, mod, is_fl in zip(
            features_list, self.projections, self.featureless
        ):
            if is_fl:
                out.append(mod.weight)  # [n_i, hidden]
            else:
                out.append(mod(feat))   # [n_i, hidden]
        return torch.cat(out, dim=0)
