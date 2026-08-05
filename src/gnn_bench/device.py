"""Device helpers shared by homogeneous and heterogeneous trainers."""
from __future__ import annotations

import torch

_CUDA_INSTALL_HINT = (
    "CUDA requested but this PyTorch is CPU-only (torch={version}).\n"
    "Install CUDA torch first, e.g.:\n"
    "  uv pip install torch torchvision torchaudio "
    "--index-url https://download.pytorch.org/whl/cu128\n"
    "See README Install."
)


def ensure_cuda_available() -> None:
    """Raise if CUDA was requested but this torch build cannot use it.

    Catches the common failure mode where ``uv pip install -e .`` pulled a
    CPU-only wheel from PyPI (``torch=...+cpu``). Fail fast with an install
    hint instead of hundreds of Optuna trials dying on
    ``Torch not compiled with CUDA enabled``.
    """
    if torch.cuda.is_available():
        return
    raise RuntimeError(_CUDA_INSTALL_HINT.format(version=torch.__version__))


def resolve_device(device: str | torch.device = "cuda") -> torch.device:
    """Build a ``torch.device`` and validate CUDA builds when needed."""
    dev = torch.device(device)
    if dev.type == "cuda":
        ensure_cuda_available()
    return dev
