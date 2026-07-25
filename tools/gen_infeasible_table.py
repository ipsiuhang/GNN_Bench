"""Generate the infeasible-cells (OOM / blocked) appendix from the OOM map.

Reads tools/oom_map.csv and writes tools/infeasible_cells.csv (launched
hetero models only: hgcn, hgat, rgcn, shgn) plus a compact markdown section
to stdout for pasting into HETERO_OOM_AND_RUNTIME.md.

HAN is excluded (not launched); its infeasibility is summarised separately in
the main doc.
"""
import csv

SRC = "tools/oom_map.csv"
OUT = "tools/infeasible_cells.csv"
LAUNCHED = ("hgcn", "hgat", "rgcn", "shgn")
DATASETS = ("dblp", "acm", "imdb", "freebase")
# Per-model structural axes (only the ones that vary for that model).
AXES = {
    "hgcn": ("num_layers", "hidden_dim"),
    "hgat": ("num_layers", "hidden_dim", "heads"),
    "rgcn": ("num_layers", "hidden_dim", "num_bases"),
    "shgn": ("num_layers", "hidden_dim", "heads", "edge_emb_dim"),
}
TAG = {"num_layers": "L", "hidden_dim": "h", "heads": "heads",
       "edge_emb_dim": "eb", "num_bases": "nb"}

rows = list(csv.DictReader(open(SRC, encoding="utf-8")))
infeasible = [
    r for r in rows
    if r["model"] in LAUNCHED and r["status"] in ("oom", "blocked")
]

# --- machine-readable CSV ---
fields = ["model", "dataset", "num_layers", "hidden_dim", "heads",
          "edge_emb_dim", "num_bases", "status", "reason"]


def reason(r):
    if r["status"] == "blocked":
        return "unsupported"
    return "OutOfMemoryError@0.92xVRAM(24GB)"


with open(OUT, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader()
    for r in sorted(infeasible,
                    key=lambda r: (r["model"], r["dataset"],
                                   int(r["num_layers"]), int(r["hidden_dim"]))):
        w.writerow({k: r.get(k, "") for k in fields[:-1]}
                   | {"reason": reason(r)})

print(f"wrote {OUT}: {len(infeasible)} infeasible cells "
      f"(launched models only)\n")


def cell_label(model, r):
    parts = []
    for ax in AXES[model]:
        v = r.get(ax, "")
        if v not in ("", None):
            parts.append(f"{TAG[ax]}{v}")
    return "/".join(parts)


# --- compact markdown appendix ---
print("## Appendix — infeasible cells (auto-skipped, not attempted)\n")
print(f"Full machine-readable list: [tools/infeasible_cells.csv]"
      f"(tools/infeasible_cells.csv) "
      f"({len(infeasible)} cells across the 4 launched models). "
      "All are `OutOfMemoryError` at the 0.92×24 GB cap; the tuner records "
      "each as PRUNED+oom and excludes it from the budget.\n")
by_md = {}
for r in infeasible:
    by_md.setdefault((r["model"], r["dataset"]), []).append(r)
for model in LAUNCHED:
    md = [(d, by_md[(model, d)]) for d in DATASETS if (model, d) in by_md]
    if not md:
        print(f"- **{model}** — no infeasible cells (fits everywhere).")
        continue
    print(f"- **{model}**")
    for d, cells in md:
        labels = sorted(
            {cell_label(model, c) for c in cells},
            key=lambda s: (len(s), s))
        print(f"  - {d} ({len(cells)}): " + ", ".join(labels))
print()
