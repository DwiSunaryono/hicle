"""Development of the decision rule of an earlier fusion version (version 2 candidate). After the cvw3 weights are chosen,
a binary task gets a threshold on the fused probability of class 1, chosen on the same inner blocked out-of-fold
probabilities: candidates = 0.5 and the 1st..99th percentiles of the fused out-of-fold score, maximising inner F1
(ties -> closest to 0.5). Multiclass tasks keep argmax. Guard (MSF_GUARD=1, default): the threshold is used only when
the inner argmax predicts class 1 at less than half of its TRAIN prevalence (the rare-class failure seen on scaniac). Prints cvw3 (argmax) vs cvw3t per dataset and the DEV mean
against the same comparators as analisis_msf.py. Usage: python analisis_ambang.py hgb|tabpfn"""
import sys
from collections import defaultdict

import os

import numpy as np

import analisis_msf as A

GUARD = os.environ.get("MSF_GUARD", "1") == "1"; TRIG = defaultdict(int)


def threshold(s, y):
    cand = np.unique(np.r_[.5, np.quantile(s, np.linspace(.01, .99, 99))]); f = [A.f1(y, (s >= t).astype(int), 2) for t in cand]; best = max(f)
    return min((t for t, v in zip(cand, f) if v >= best - 1e-9), key=lambda t: abs(t - .5))


def decide(P, c, t):
    return c[(P[:, 1] >= t).astype(int)] if t is not None else c[P.argmax(1)]


if __name__ == "__main__":
    import glob
    import os
    D = defaultdict(list)
    for f in sorted(glob.glob(f"{A.R}/out/{A.HEAD}/*.npz")):
        task = os.path.basename(f)[:-4]; ds = task.rsplit("_o", 1)[0]; m = np.load(f)
        a = np.load(A.SHORT / f"{task}.c3_state.{A.HEAD}.npz"); b = np.load(A.LONG / f"{task}.catch22_xg_state.{A.HEAD}.npz"); c = m["classes"]; y = m["y_test"]
        oof = [m["oof_short"], m["oof_long"], m["oof_union"]]; test = [a["prob"], b["prob"], m["union_test"]]; w = A.choose(A.G3, oof, m["y_train"], c)
        Fo = sum(w[i] * oof[i] for i in range(3)); Ft = sum(w[i] * test[i] for i in range(3)); t = threshold(Fo[:, 1], (m["y_train"] == c[1]).astype(int)) if len(c) == 2 else None
        if t is not None and GUARD and (Fo.argmax(1) == 1).mean() >= 0.5 * (m["y_train"] == c[1]).mean():
            t = None  # guard: argmax already predicts class 1 at >= half its TRAIN prevalence; keep argmax
        TRIG[ds] += t is not None
        g = np.load(A.SHORT / f"{task}.c3_state.autogluon.npz")
        r = {"cvw3": A.f1(y, decide(Ft, c, None), len(c)), "cvw3t": A.f1(y, decide(Ft, c, t), len(c)), "short": A.f1(y, c[test[0].argmax(1)], len(c)),
             "ag_short": A.f1(y, c[g["prob"].argmax(1)], len(c))}
        D[ds].append(r)
    keys = ["cvw3", "cvw3t", "short", "ag_short"]; M = np.array([[np.mean([r[k] for r in D[ds]]) for k in keys] for ds in D])
    print("threshold used per dataset:", dict(TRIG))
    for ds, row in zip(D, M):
        print(f"{A.HEAD} {ds:10s}" + "".join(f" {k} {v:6.2f}" for k, v in zip(keys, row)))
    print(f"{A.HEAD} MEAN      " + "".join(f" {k} {v:6.2f}" for k, v in zip(keys, M.mean(0))))
    for j, ref in ((0, "cvw3"), (2, "short"), (3, "ag_short")):
        d = M[:, 1] - M[:, j]; print(f"  cvw3t-{ref}: {d.mean():+.2f} ({int((d > 0).sum())}/{len(d)}, min {d.min():+.2f})")
