"""Missing-class sensitivity (DAJ robustness table): HiCLE minus AutoGluon + TabPFN-3 on the headline 34 datasets,
without the task-splits whose inner validation folds miss a TRAIN class. A unit task is faulty when a validation group
of <work>/folds_lokal lacks a TRAIN class (structural: the class sits in one unit); a time task is faulty when a scored
forward block (block 1 or 2 of <work>/folds) or the earlier blocks that fit it lack a TRAIN class; a unit task also when the
fit units of a fold lack a TRAIN class (definition of the R5 report, section 5).
Aggregation as everywhere (dataset means, canonical order, 5000 bootstrap draws, seed 20261120, Wilcoxon).
Reads <regen>/per_task.csv (HICLE_REGEN); output <regen>/sensitivitas_kelas.txt. Usage: python sensitivitas_kelas.py"""
import csv
import glob
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

R = Path(__file__).resolve().parent; D = R / os.environ.get("HICLE_REGEN", "regen_lokal")
WORK = {"dev": R, "con": R / "con", "kts": R / "kts", "f2": R / "f2", "f3": R / "f3", "f4": R / "f4"}
rows = [r for r in csv.DictReader(open(D / "per_task.csv")) if r["round"] in ("29", "f4") and r["dataset"] != "dsadc"]
ORDER = list(dict.fromkeys(r["dataset"] for r in csv.DictReader(open(D / "per_task.csv"))))


def boot(x):
    rng = np.random.default_rng(20261120); bm = [rng.choice(x, len(x)).mean() for _ in range(5000)]
    return float(np.quantile(bm, .025)), float(np.quantile(bm, .975))


faulty = {}
for r in rows:
    t = r["task"]; W = next(w for w in WORK.values() if (w / "zoo" / t).is_dir())
    a = np.load(glob.glob(str(W / "assets" / f"{t}.*.npz"))[0]); y = a["y_train"]; cls = set(np.unique(y))
    if r["protocol"] == "unit":
        g = np.load(W / "folds_lokal" / f"{t}.npz")["fold"]
        bad = any(set(np.unique(y[g == k])) != cls or set(np.unique(y[g != k])) != cls for k in np.unique(g))
        kind = "structural" if bad else None
    else:
        z = np.load(W / "zoo_maju" / t / "short_hgb.npz"); val = z["val"]; b = np.load(W / "folds" / f"{t}.npz")["fold"]
        tt = z["time"] if "time" in z.files else None
        bad = False
        for v in (1, 2):
            va = (b == v) & val
            if not va.any():
                continue
            fit = np.flatnonzero(b < v) if tt is None else np.flatnonzero((b < v) & (tt + float(r.get("horizon") or 0) < tt[va].min()))
            bad = bad or set(np.unique(y[va])) != cls or set(np.unique(y[fit])) != cls
        kind = "temporal" if bad else None
    if kind:
        faulty[t] = kind
out = [f"# faulty task-splits: {len(faulty)} (structural {sum(v == 'structural' for v in faulty.values())}, temporal {sum(v == 'temporal' for v in faulty.values())})",
       "# " + " ".join(sorted(faulty))]
for lab, keep in (("all", lambda r: True), ("without faulty", lambda r: r["task"] not in faulty)):
    g = defaultdict(list)
    for r in rows:
        if keep(r):
            g[r["dataset"]].append(float(r["main"]) - float(r["ag_tpf"]))
    x = np.array([np.mean(g[d]) for d in ORDER if d in g]); lo, hi = boot(x)
    out.append(f"main-ag_tpf {lab:15s} n={len(x)} {x.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] pos {(x > 0).sum()}/{len(x)} p={wilcoxon(x).pvalue:.2g}")
print("\n".join(out)); (D / "sensitivitas_kelas.txt").write_text("\n".join(out) + "\n")
