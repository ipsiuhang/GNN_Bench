import csv
import collections

rows = list(csv.DictReader(open("tools/oom_map.csv", encoding="utf-8")))
print("STATUS VALUES:", dict(collections.Counter(r["status"] for r in rows)))


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


agg = collections.defaultdict(
    lambda: dict(tot=0, ok=0, oom=0, blk=0, err=0,
                 maxep=0.0, maxtrial=0.0, maxpeak=0.0, sumtrial=0.0))
for r in rows:
    k = (r["model"], r["dataset"])
    a = agg[k]
    a["tot"] += 1
    s = r["status"]
    if s == "ok":
        a["ok"] += 1
    elif s == "oom":
        a["oom"] += 1
    elif s == "blocked":
        a["blk"] += 1
    else:
        a["err"] += 1
    if s == "ok":
        vt = f(r["trial_est_min"])
        if vt is not None:
            a["sumtrial"] += vt
        for col, key in [("per_epoch_s", "maxep"),
                         ("trial_est_min", "maxtrial"),
                         ("peak_gb", "maxpeak")]:
            v = f(r[col])
            if v is not None and v > a[key]:
                a[key] = v

print()
hdr = ("model", "dataset", "tot", "ok", "oom", "blk",
       "maxtrial_min", "maxpeak_gb", "fullgrid_h")
print("{:6} {:9} {:>3} {:>3} {:>3} {:>3} {:>12} {:>10} {:>10}".format(*hdr))
for k in sorted(agg):
    a = agg[k]
    print("{:6} {:9} {:3d} {:3d} {:3d} {:3d} {:12.1f} {:10.2f} {:10.2f}".format(
        k[0], k[1], a["tot"], a["ok"], a["oom"], a["blk"],
        a["maxtrial"], a["maxpeak"], a["sumtrial"] / 60.0))

print()
print("--- slowest feasible cells (trial_est_min desc, top 20) ---")
ok = [r for r in rows if r["status"] == "ok" and f(r["trial_est_min"])]
ok.sort(key=lambda r: -f(r["trial_est_min"]))
for r in ok[:20]:
    print("{:6} {:9} L{} h{} heads{} eb{} nb{}  ep={:.2f}s "
          "trial={:.1f}min peak={:.1f}GB".format(
              r["model"], r["dataset"], r["num_layers"], r["hidden_dim"],
              r["heads"], r["edge_emb_dim"], r["num_bases"],
              f(r["per_epoch_s"]), f(r["trial_est_min"]), f(r["peak_gb"])))
