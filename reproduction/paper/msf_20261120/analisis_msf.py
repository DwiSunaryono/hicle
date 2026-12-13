"""DEV screen analysis. Members per task: short = c3_state test probabilities (shared_c3_20261119/results), long =
catch22_xg_state (con_c3_20261119/posthoc_catch22xg/dev), union = one model on short + long + STATE (out/<head>).
Candidates:
  equal   (short + long) / 2
  cvw2    weight on short in {0, .25, .5, .75, 1}, chosen by inner out-of-fold F1 inside TRAIN
  cvw3    weights on (short, long, union) on the 0.25 simplex grid, chosen the same way
  cvw3_rnd  ablation: cvw3 with weights chosen on shuffled stratified folds (out/<head>_rnd)
Ties go to the weights closest to uniform. Comparators: the single members and AutoGluon on short (earlier comparator runs
audit, c3_state.autogluon) and on union (out/ag). Usage: python analisis_msf.py hgb|tabpfn"""
import glob
import itertools
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

HEAD = sys.argv[1]; R = Path(__file__).resolve().parent; E = R.parent
SHORT = E / "shared_c3_20261119/results"; LONG = E / "con_c3_20261119/posthoc_catch22xg/dev"
G2 = [np.array([w, 1 - w, 0]) for w in (0, .25, .5, .75, 1)]
G3 = [np.array(w) / 4 for w in itertools.product(range(5), repeat=3) if sum(w) == 4]


def f1(y, p, ntr):
    # HICLE_METRIK=macro: macro-F1 for every task (DAJ metric standardization, 7 Dec 2026); classes are those present in the
    # true or predicted labels and a class without a true or predicted row is absent from the average (Eq. 8 of the
    # manuscript). Default: the archived mixed rule (macro-F1 for two classes, weighted F1 for three or more).
    if os.environ.get("HICLE_METRIK") == "macro":
        return 100 * f1_score(y, p, average="macro")
    return 100 * f1_score(y, p, average="macro" if ntr == 2 else "weighted")


def choose(grid, oof, y, c):
    s = [f1(y, c[sum(w[i] * oof[i] for i in range(3)).argmax(1)], len(c)) for w in grid]; best = max(s)
    tied = [w for w, v in zip(grid, s) if v >= best - 1e-9]; return min(tied, key=lambda w: np.abs(w - w.sum() / 3).sum())


def table():
    D = defaultdict(list); WS = defaultdict(list)
    for f in sorted(glob.glob(f"{R}/out/{HEAD}/*.npz")):
        task = os.path.basename(f)[:-4]; ds = task.rsplit("_o", 1)[0]; m = np.load(f); a = np.load(SHORT / f"{task}.c3_state.{HEAD}.npz"); b = np.load(LONG / f"{task}.catch22_xg_state.{HEAD}.npz")
        c = m["classes"]; assert np.array_equal(a["classes"], c) and np.array_equal(b["classes"], c) and np.array_equal(a["y"], m["y_test"]); y = m["y_test"]
        oof = [m["oof_short"], m["oof_long"], m["oof_union"]]; test = [a["prob"], b["prob"], m["union_test"]]
        w2 = choose(G2, oof, m["y_train"], c); w3 = choose(G3, oof, m["y_train"], c)
        P = {"short": test[0], "long": test[1], "union": test[2], "equal": (test[0] + test[1]) / 2,
             "cvw2": sum(w2[i] * test[i] for i in range(3)), "cvw3": sum(w3[i] * test[i] for i in range(3))}
        g = np.load(SHORT / f"{task}.c3_state.autogluon.npz"); u = np.load(R / "out/ag" / f"{task}.npz")
        assert np.array_equal(g["y"], y) and np.array_equal(u["y"], y) and np.array_equal(np.asarray(g["classes"], int), c)
        P["ag_short"] = g["prob"]; P["ag_union"] = u["prob"]
        rf = R / "out" / f"{HEAD}_rnd" / f"{task}.npz"
        if rf.exists():
            q = np.load(rf); wr = choose(G3, [q["oof_short"], q["oof_long"], q["oof_union"]], q["y_train"], c); P["cvw3_rnd"] = sum(wr[i] * test[i] for i in range(3))
        D[ds].append({k: f1(y, c[v.argmax(1)], len(c)) for k, v in P.items()}); WS[ds].append("/".join(f"{x:g}" for x in w3))
    return D, WS


if __name__ == "__main__":
    D, WS = table(); keys = list(next(iter(D.values()))[0]); M = np.array([[np.mean([r[k] for r in D[ds]]) for k in keys] for ds in D])
    print(HEAD, "datasets", len(D), "tasks", sum(len(v) for v in D.values()))
    print("  " + " " * 10 + "".join(f"{k:>9s}" for k in keys))
    for ds, row in zip(D, M):
        print(f"  {ds:10s}" + "".join(f"{v:9.2f}" for v in row) + "   w3 " + " ".join(WS[ds]))
    print("  MEAN      " + "".join(f"{v:9.2f}" for v in M.mean(0)))
    for k in [k for k in ("equal", "cvw2", "cvw3", "cvw3_rnd") if k in keys]:
        j = keys.index(k)
        print(f"  {k}: " + "; ".join(f"-{r} {(M[:, j] - M[:, keys.index(r)]).mean():+.2f} ({int((M[:, j] > M[:, keys.index(r)]).sum())}/7, min {(M[:, j] - M[:, keys.index(r)]).min():+.2f})"
                                     for r in ("short", "long", "union", "ag_short", "ag_union", "cvw3") if r != k))
