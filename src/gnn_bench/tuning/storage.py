"""Per-dataset JournalStorage with Windows-safe open lock.

Each study is persisted in its own ``<dataset>.log`` file under
``storage_dir``. The backend manages its own file handle; callers do NOT
need to (and cannot) close it -- Optuna 4.x ``JournalFileBackend`` has
no ``close()`` method.
"""
from __future__ import annotations

from pathlib import Path

import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock


def make_storage(
    storage_dir: Path | str, dataset: str
) -> tuple[JournalStorage, JournalFileBackend]:
    """Return ``(storage, backend)`` for ``<storage_dir>/<dataset>.log``.

    The backend is returned for type-completeness but does not require
    cleanup; the file handle is managed internally by Optuna."""
    storage_dir = Path(storage_dir)
    storage_dir.mkdir(parents=True, exist_ok=True)
    log_path = str(storage_dir / f"{dataset}.log")
    backend = JournalFileBackend(log_path, lock_obj=JournalFileOpenLock(log_path))
    storage = JournalStorage(backend)
    return storage, backend


__all__ = ["make_storage"]
