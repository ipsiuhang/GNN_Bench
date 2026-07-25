"""Quick OOM-fail-fast probe on a heavy tolokers cell.

Not part of the test suite — just a one-shot validation that
`set_per_process_memory_fraction(0.92)` causes a clean
`torch.cuda.OutOfMemoryError` instead of silent WDDM swap.
"""
import time

import torch

from gat.train import HParams, run_one


def main() -> None:
    # Max-size cell: 4 layers x 512 hidden x 8 heads on tolokers.
    hp = HParams(
        num_layers=4, hidden_dim=512, heads=8, dropout=0.3,
        lr=0.01, weight_decay=1e-4, max_epochs=10, patience=5,
    )
    t0 = time.time()
    try:
        r = run_one("tolokers", 0, 0, hp, data_root="./data", device="cuda")
        dt = time.time() - t0
        print(f"FIT: completed in {dt:.1f}s  status={r['status']}  "
              f"test={r['test_at_best_val']:.4f}")
    except torch.cuda.OutOfMemoryError as e:
        dt = time.time() - t0
        print(f"OOM cleanly caught in {dt:.1f}s: {type(e).__name__}: "
              f"{str(e)[:200]}")
    except RuntimeError as e:
        dt = time.time() - t0
        msg = str(e)
        kind = "OOM-like" if "out of memory" in msg.lower() else "other"
        print(f"RuntimeError ({kind}) in {dt:.1f}s: {msg[:200]}")


if __name__ == "__main__":
    main()
