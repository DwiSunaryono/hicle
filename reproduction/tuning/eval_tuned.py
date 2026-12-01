"""Tuned minus fixed HiCLE on 34 tasks (one task per dataset, seed base 20118), from the per-task scores in results/.
Dataset-level means, bootstrap over datasets (5000 draws, generator seed 20261120), Wilcoxon signed-rank test, and the
median ratio of tuned over fixed fit time for pairs whose two runs share a host. Same computation as the audit of the
supplemental runs. Usage: python eval_tuned.py [results folder]"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


def boot(x):
    rng = np.random.default_rng(20261120); x = np.asarray(x)
    m = rng.choice(x, (5000, len(x))).mean(1)
    return round(float(np.quantile(m, .025)), 2), round(float(np.quantile(m, .975)), 2)


if __name__ == "__main__":
    R = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "results"
    T, F = ({r["task"]: r for r in csv.DictReader(open(R / f"{n}_per_task.csv"))} for n in ("tuned", "fixed"))
    dd = {t: float(T[t]["f1"]) - float(F[t]["f1"]) for t in T}; tc = []
    for sub in ("all", "unit", "time"):
        x = [dd[t] for t in T if sub == "all" or T[t]["protocol"] == sub]; lo, hi = boot(x)
        tc.append(dict(contrast="HiCLE tuned - fixed (seed 20118)", subset=sub, n_datasets=len(x), mean=round(float(np.mean(x)), 2),
                       median=round(float(np.median(x)), 2), positive=sum(v > 1e-9 for v in x), negative=sum(v < -1e-9 for v in x),
                       lo=lo, hi=hi, p_wilcoxon=round(float(wilcoxon(x).pvalue), 4)))
    for name, key in (("tuned", T), ("fixed", F)):
        x = [float(key[t]["delta"]) for t in T]; lo, hi = boot(x)
        tc.append(dict(contrast=f"HiCLE {name} - AutoGluon+TabPFN-3 (same 34 tasks)", subset="all", n_datasets=len(x), mean=round(float(np.mean(x)), 2),
                       median=round(float(np.median(x)), 2), positive=sum(v > 0 for v in x), negative=sum(v < 0 for v in x), lo=lo, hi=hi,
                       p_wilcoxon=round(float(wilcoxon(x).pvalue), 6)))
    w = csv.DictWriter(sys.stdout, fieldnames=list(tc[0]), lineterminator="\n"); w.writeheader(); w.writerows(tc)
    same = [float(T[t]["fit_s"]) / float(F[t]["fit_s"]) for t in T if T[t]["host"] == F[t]["host"]]
    print(f"fit time tuned/fixed, same host: n={len(same)}, median={np.median(same):.1f}")
