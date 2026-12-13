"""Factorial subset of the decomposition (Figures 2-4 and Box 1 of the DAJ manuscript): short -> four scales on new
units, the same tasks under random and blocked (aligned) inner folds, rounds 0-4 (with the confirmation round) and 5-9.
Per term: dataset means over tasks, mean over datasets, 95% percentile bootstrap (5000 draws, seed 20261120, datasets in
first-appearance order of <regen>/per_task.csv). Also the share of changed single selections that score lower on TEST.
Reads <regen>/teori_per_task.csv (HICLE_REGEN, default regen_lokal) and appends the section to <regen>/teori.txt.
Usage: python teori_faktorial.py"""
import csv
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent; D = R / os.environ.get("HICLE_REGEN", "regen_lokal")
ORDER = list(dict.fromkeys(r["dataset"] for r in csv.DictReader(open(D / "per_task.csv"))))


def boot(x):
    rng = np.random.default_rng(20261120); bm = [rng.choice(x, len(x)).mean() for _ in range(5000)]
    return float(np.quantile(bm, .025)), float(np.quantile(bm, .975))


rows = [r for r in csv.DictReader(open(D / "teori_per_task.csv")) if r["pair"] == "short->four" and r["protocol"] == "unit"]
by = defaultdict(dict)
for r in rows:
    by[(r["round"], r["task"])][r["regime"]] = r
out = ["", "# Factorial subset, short->four, same tasks under both regimes (dataset means, canonical order)"]
for lab, rk in (("0-4", ("29", "f4")), ("5-9", ("s59",))):
    pairs = [(v["random"], v["aligned"]) for (rnd, t), v in by.items() if rnd in rk and "random" in v and "aligned" in v and v["aligned"]["dataset"] != "dsadc"]
    for term in ("dT", "G", "G_cx", "dR", "dB", "MV", "MT", "rho1", "opt1"):
        cells = []
        for j, name in ((0, "random"), (1, "blocked")):
            g = defaultdict(list)
            for p in pairs:
                g[p[j]["dataset"]].append(float(p[j][term]))
            x = np.array([np.mean(g[d]) for d in ORDER if d in g]); lo, hi = boot(x)
            cells.append(f"{name} {x.mean():+.2f} [{lo:+.2f},{hi:+.2f}]")
        out.append(f"  {lab} {term:9s} {cells[0]} | {cells[1]}")
    for j, name in ((0, "random"), (1, "blocked")):
        ch = sum(int(float(p[j]["changed"])) for p in pairs); rv = sum(int(float(p[j]["reversal"])) for p in pairs)
        out.append(f"  {lab} {name}: single pick changes {ch}/{len(pairs)}, reversal {rv}/{ch} ({rv / ch:.2f})")
text = "\n".join(out) + "\n"
print(text)
with open(D / "teori.txt", "a") as fh:
    fh.write(text)
