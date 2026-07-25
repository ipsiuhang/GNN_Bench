"""gnn_bench — unified PyG dataloader + metric scorer for 22 node-classification datasets (18 homogeneous + 4 HGB)."""
from .datasets import (
    DATASET_REGISTRY,
    SCHEMA_VERSION,
    DatasetSpec,
    PreparedDataset,
    get_dataset,
    get_spec,
    list_datasets,
)
from .metrics import accuracy, get_loss, get_metric, roc_auc_binary

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "SCHEMA_VERSION",
    "DatasetSpec",
    "PreparedDataset",
    "DATASET_REGISTRY",
    "get_spec",
    "list_datasets",
    "get_dataset",
    "accuracy",
    "roc_auc_binary",
    "get_metric",
    "get_loss",
]
