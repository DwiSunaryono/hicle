"""Metric sensitivity on the corrected main version (R5 + fold-local statistics), from stored predictions only. The
selection rule is unchanged (committees chosen by OOF F1, as in regen_lokal.py, MODE=lokal); only the TEST score is
replaced by the archived mixed F1, balanced accuracy, or the geometric mean of per-class recall (G-mean; a class with zero recall
gives zero). Classes are those present in the TEST labels. Reports (a) HiCLE minus AutoGluon + TabPFN-3 on the headline
34 datasets and (b) the validation-expansion interaction on new units, splits 0-4 and 5-9 (cells A-D as regen_lokal.py).
Aggregation as everywhere: task -> dataset mean -> unweighted mean over datasets; 5000 bootstrap draws over datasets,
seed 20261120, datasets in first-appearance order of regen_lokal/per_task.csv; Wilcoxon over dataset means.
Output regen_lokal/metrik.txt. Usage: python regen_lokal_metrik.py"""
import csv
import os
from collections import defaultdict

os.environ["MODE"] = "lokal"
os.environ.setdefault("HICLE_REGEN", "regen_lokal")
import numpy as np  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

import regen_lokal as RL  # noqa: E402

ORDER = list(dict.fromkeys(r["dataset"] for r in csv.DictReader(open(RL.R / os.environ.get("HICLE_REGEN", "regen_lokal") / "per_task.csv"))))


def metrics(y, pred, task_f1, ncls):
    """Primary score (task_f1, the metric of the run) and the sensitivity metrics. ncls is the number of TRAIN classes,
    which sets the archived mixed rule (macro-F1 for two classes, weighted F1 otherwise)."""
    cls = np.unique(y); rec = np.array([np.mean(pred[y == k] == k) for k in cls])
    return dict(F1=task_f1, mixedF1=100 * f1_score(y, pred, average="macro" if ncls == 2 else "weighted"),
                BA=100 * rec.mean(), Gmean=100 * (0.0 if np.any(rec == 0) else float(np.exp(np.mean(np.log(rec))))))


def comm(T, sel, c, y):
    P = sum(T[k] for k in sel) / len(sel); pred = c[P.argmax(1)]
    return metrics(y, pred, RL.f1(y, pred, len(c)), len(c))


def summary(D):
    x = np.array([np.mean(D[d]) for d in ORDER if d in D]); lo, hi = RL.boot(x)
    p = float(wilcoxon(x).pvalue) if np.any(x != 0) else 1.0
    return f"{x.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] pos {(x > 0).sum()}/{len(x)} p={p:.2g}"


if __name__ == "__main__":
    rows = list(csv.DictReader(open(RL.R / os.environ.get("HICLE_REGEN", "regen_lokal") / "per_task.csv")))
    MAIN = defaultdict(lambda: defaultdict(list)); INT = defaultdict(lambda: defaultdict(list))
    for r in rows:
        t, rnd = r["task"], r["round"]
        sname = next(s for s in RL.WORK if (RL.work(s, rnd) / "zoo" / t).is_dir()); W = RL.work(sname, rnd)
        Zt = {k: np.load(W / "zoo" / t / f"{k}.npz") for k in RL.ALL}; z0 = Zt[RL.ALL[0]]; c, y, yte = z0["classes"], z0["y_train"], z0["y_test"]
        T = {k: Zt[k]["test"] for k in RL.ALL}
        head = rnd in ("29", "f4") and r["dataset"] != "dsadc"
        if head:
            h = comm(T, r["main_members"].split("+"), c, yte)
            assert abs(h["F1"] - float(r["main"])) < 1e-6, f"{t}: committee F1 differs from per_task.csv"
            a = np.load(W / "out" / "ag_tpf" / f"{t}.npz")
            if os.environ.get("HICLE_METRIK") == "macro" and len(a["classes"]) == 2:  # retrained with eval_metric=f1_macro
                a = np.load(W / "out" / "ag_tpf_m" / f"{t}.npz")
            pa = a["classes"][a["prob"].argmax(1)]
            g = metrics(a["y"], pa, RL.f1(a["y"], pa, len(a["classes"])), len(a["classes"]))
            assert abs(g["F1"] - float(r["ag_tpf"])) < 1e-6, f"{t}: AutoGluon F1 differs from per_task.csv"
            for m in h:
                MAIN[m][r["dataset"]].append(h[m] - g[m])
        rs = W / "zoo_rnd_lokal" / t
        if r["protocol"] == "unit" and r["A"] and rs.is_dir() and r["dataset"] != "dsadc":
            Zo = {k: np.load(W / "zoo_lokal" / t / f"{k}.npz") for k in RL.ALL}; Zr = {k: np.load(rs / f"{k}.npz") for k in RL.ALL}
            cell = {"A": comm(T, RL.order(y, Zr, c, names=RL.SHORT)[0][:5], c, yte), "B": comm(T, RL.order(y, Zo, c, names=RL.SHORT)[0][:5], c, yte),
                    "C": comm(T, RL.order(y, Zr, c)[0][:5], c, yte), "D": comm(T, RL.order(y, Zo, c)[0][:5], c, yte)}
            for k in "ABCD":
                assert abs(cell[k]["F1"] - float(r[k])) < 1e-6, f"{t}: cell {k} differs from per_task.csv"
            blk = "0-4" if rnd in ("29", "f4") else "5-9"
            for m in cell["A"]:
                INT[(blk, m)][r["dataset"]].append((cell["D"][m] - cell["B"][m]) - (cell["C"][m] - cell["A"][m]))
    out = ["# (a) HiCLE minus AutoGluon + TabPFN-3, headline 34 datasets"]
    out += [f"{m:8s} {summary(D)}" for m, D in MAIN.items()]
    out.append("# (b) validation-expansion interaction on new units (D-B)-(C-A)")
    out += [f"{blk} {m:8s} {summary(D)}" for (blk, m), D in sorted(INT.items())]
    print("\n".join(out)); (RL.R / os.environ.get("HICLE_REGEN", "regen_lokal") / "metrik.txt").write_text("\n".join(out) + "\n")
