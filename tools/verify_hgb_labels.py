"""Phase 0a: prove whether PyG's HGBDataset test labels are REAL or randomized.

Background
----------
PyG's ``HGBDataset`` docstring claims test labels are "randomly given to prevent
data leakage". The HGB authors hold out real test labels for their leaderboard.
We have raw author files under ``HGN/data/NC/<NAME>/`` that the user asserts are
REAL. This script settles the question empirically with three checks per dataset:

  1. RAW-FILE IDENTITY: md5(NC/label.dat.test) vs md5(PyG-raw/label.dat.test).
     If identical, PyG downloads the very same file NC ships.
  2. PROCESS FIDELITY: does PyG's *processed* ``y[test_mask]`` equal the labels
     in its own raw ``label.dat.test``? This is what ``get_dataset`` consumes.
     If yes, PyG does NOT randomize in ``process()`` (code reads verbatim).
  3. NC-vs-PyG AGREEMENT: does PyG's processed ``y[test_mask]`` equal the NC
     real labels (after the per-type node-id remap)?

Verdict per dataset:
  * A2  -> NC real AND PyG processed == NC real  => NO merge needed.
  * A1  -> NC real but PyG processed randomized   => merge NC labels.
  * B   -> NC itself looks held-out               => re-split train nodes.

Run:
  python -m tools.verify_hgb_labels \
      --nc-root ../HGN/data/NC --hgb-root ../HGN/data/HGB
"""
from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import torch
from torch_geometric.datasets import HGBDataset


# Raw node-type id of the target type is 0 for every HGB NC dataset.
TARGET_TYPE_NAME = {"DBLP": "author", "ACM": "paper", "IMDB": "movie",
                    "Freebase": "book"}
TARGET_TYPE_ID = {"DBLP": 0, "ACM": 0, "IMDB": 0, "Freebase": 0}
PYG_NAME = {"DBLP": "dblp", "ACM": "acm", "IMDB": "imdb", "Freebase": "freebase"}


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def read_test_labels(path: Path, multi_label: bool) -> dict[int, object]:
    """raw node_id -> label (int) or frozenset(int) for multi-label."""
    out: dict[int, object] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            nid = int(parts[0])
            if multi_label:
                out[nid] = frozenset(int(c) for c in parts[3].split(","))
            else:
                out[nid] = int(parts[3])
    return out


def target_id_remap(node_dat: Path, target_type_id: int) -> dict[int, int]:
    """raw node id -> 0..N_target-1 (PyG per-type local index order)."""
    remap: dict[int, int] = {}
    counter = 0
    with node_dat.open(encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            nid, ntype = int(parts[0]), int(parts[2])
            if ntype == target_type_id:
                remap[nid] = counter
                counter += 1
    return remap


def _pyg_label(y_row: torch.Tensor, multi_label: bool) -> object:
    if multi_label:
        return frozenset(i for i, v in enumerate(y_row.tolist()) if v > 0.5)
    return int(y_row)


def verify(name: str, nc_root: Path, hgb_root: Path) -> str:
    print(f"\n=========== {name} ===========")
    multi = (name == "IMDB")
    nc_dir = nc_root / name
    pyg_raw_dir = hgb_root / PYG_NAME[name] / "raw" / name

    # --- Check 1: raw-file identity ---
    nc_test = nc_dir / "label.dat.test"
    pyg_test = pyg_raw_dir / "label.dat.test"
    raw_identical = None
    if pyg_test.exists():
        raw_identical = _md5(nc_test) == _md5(pyg_test)
        print(f"  [1] raw label.dat.test identical (NC vs PyG-raw): {raw_identical}")
    else:
        print(f"  [1] PyG raw file not found at {pyg_test} (will rely on processed)")

    # --- Load PyG processed (what get_dataset consumes) ---
    data = HGBDataset(root=str(hgb_root), name=name)[0]
    target = TARGET_TYPE_NAME[name]
    y = data[target].y
    test_mask = data[target].test_mask
    test_idx = test_mask.nonzero(as_tuple=False).view(-1).tolist()
    print(f"  target='{target}'  y.shape={tuple(y.shape)}  "
          f"test_mask.sum={len(test_idx)}")

    # --- Check 2: PyG processed vs PyG-raw label.dat.test ---
    remap_pyg = target_id_remap(pyg_raw_dir / "node.dat", TARGET_TYPE_ID[name])
    pyg_raw_labels = read_test_labels(pyg_test, multi)
    m2 = mm2 = 0
    for raw_id, raw_lbl in pyg_raw_labels.items():
        li = remap_pyg.get(raw_id)
        if li is None or li >= y.size(0):
            continue
        if _pyg_label(y[li], multi) == raw_lbl:
            m2 += 1
        else:
            mm2 += 1
    tot2 = m2 + mm2
    pct2 = 100.0 * m2 / tot2 if tot2 else 0.0
    print(f"  [2] PyG processed == PyG-raw labels: {m2}/{tot2} = {pct2:.2f}%")

    # --- Check 3: PyG processed vs NC real labels ---
    remap_nc = target_id_remap(nc_dir / "node.dat", TARGET_TYPE_ID[name])
    nc_labels = read_test_labels(nc_test, multi)
    m3 = mm3 = 0
    examples = []
    for raw_id, raw_lbl in nc_labels.items():
        li = remap_nc.get(raw_id)
        if li is None or li >= y.size(0):
            continue
        if _pyg_label(y[li], multi) == raw_lbl:
            m3 += 1
        else:
            mm3 += 1
            if len(examples) < 5:
                examples.append((raw_id, raw_lbl, _pyg_label(y[li], multi)))
    tot3 = m3 + mm3
    pct3 = 100.0 * m3 / tot3 if tot3 else 0.0
    print(f"  [3] PyG processed == NC real labels:  {m3}/{tot3} = {pct3:.2f}%")
    if examples:
        print(f"      example mismatches (raw_id, nc, pyg): {examples}")

    # --- Distribution sanity (single-label only) ---
    if not multi and test_idx:
        pyg_dist = dict(sorted(Counter(y[test_mask].tolist()).items()))
        nc_dist = dict(sorted(Counter(
            v for v in nc_labels.values()).items()))
        print(f"  [dist] PyG test y: {pyg_dist}")
        print(f"  [dist] NC  test y: {nc_dist}")

    # --- Verdict ---
    nc_real = True  # user asserts NC is real; treated as ground truth
    pyg_matches_nc = pct3 >= 99.9
    if nc_real and pyg_matches_nc:
        verdict = "A2 (PyG processed already REAL -> NO merge needed)"
    elif nc_real and not pyg_matches_nc:
        verdict = "A1 (PyG randomized -> MERGE NC labels into test set)"
    else:
        verdict = "B (NC held-out -> re-split train nodes)"
    print(f"  >>> VERDICT: {verdict}")
    return verdict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nc-root", default="../HGN/data/NC")
    ap.add_argument("--hgb-root", default="../HGN/data/HGB")
    ap.add_argument("--datasets", nargs="+",
                    default=["DBLP", "ACM", "IMDB", "Freebase"])
    args = ap.parse_args()

    results = {}
    for name in args.datasets:
        results[name] = verify(name, Path(args.nc_root), Path(args.hgb_root))

    print("\n=========== SUMMARY ===========")
    for name, v in results.items():
        print(f"  {name:<9} {v}")


if __name__ == "__main__":
    main()
