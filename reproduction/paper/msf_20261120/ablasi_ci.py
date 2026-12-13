"""Uncertainty for the scale-pool ablation table (Table 12 in the DAJ manuscript), from stored per-task values only
(regen_lokal/rinci_per_task.csv). Same aggregation as regen_lokal_rinci.py: task -> dataset mean -> unweighted mean
over datasets; 95% percentile interval from 5000 bootstrap draws over datasets, seed 20261120, datasets in their
first-appearance order in regen_lokal/per_task.csv. Reports long-only and short-only pools minus AutoGluon+TabPFN-3,
and the long-minus-short contrast, per round and deployment scenario. Means must equal the published table.
Output regen_lokal/ablasi_ci.txt. Usage: python ablasi_ci.py"""
import csv
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent / os.environ.get("HICLE_REGEN", "regen_lokal")
order = list(dict.fromkeys(r["dataset"] for r in csv.DictReader(open(R / "per_task.csv"))))
rows = list(csv.DictReader(open(R / "rinci_per_task.csv")))


def boot(x):
    rng = np.random.default_rng(20261120); bm = [rng.choice(x, len(x)).mean() for _ in range(5000)]
    return float(np.quantile(bm, .025)), float(np.quantile(bm, .975))


def f(v):
    return None if v in ("", "None") else float(v)


out = []
for rl, rk in (("0-4", "29"), ("5-9", "s59")):
    for pn in ("unit", "time"):
        for name, fn in (("long - AG", lambda d: f(d["pool:long"]) - f(d["ag_tpf"])),
                         ("short - AG", lambda d: f(d["pool:short"]) - f(d["ag_tpf"])),
                         ("long - short", lambda d: f(d["pool:long"]) - f(d["pool:short"]))):
            D = defaultdict(list)
            for d in rows:
                if d["round"] == rk and d["protocol"] == pn and None not in (f(d["pool:long"]), f(d["pool:short"]), f(d["ag_tpf"])):
                    D[d["dataset"]].append(fn(d))
            x = np.array([np.mean(D[k]) for k in order if k in D]); lo, hi = boot(x)
            out.append(f"{rl} {pn:4s} {name:12s} n={len(x):2d} {x.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] pos {(x > 0).sum()}/{len(x)}")
(R / "ablasi_ci.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
