"""Loss factory keyed by spec.loss_kind."""
from __future__ import annotations

import torch.nn as nn

from ..datasets.spec import DatasetSpec


def get_loss(spec: DatasetSpec) -> nn.Module:
    """Return the loss module matching spec.loss_kind.

    * cross_entropy → expects logits [N, C] and long target [N]
    * bce_logits    → expects logits [N] (or [N, 1]) and float target [N]
    """
    if spec.loss_kind == "cross_entropy":
        return nn.CrossEntropyLoss()
    if spec.loss_kind == "bce_logits":
        return nn.BCEWithLogitsLoss()
    raise ValueError(f"{spec.name}: unknown loss_kind {spec.loss_kind!r}")
