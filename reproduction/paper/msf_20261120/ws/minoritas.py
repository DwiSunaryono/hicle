"""Minority-class performance of HiCLE and AutoGluon with TabPFN-3 on the pooled 34 datasets, from stored TEST
probabilities (HiCLE: average of the five published committee members; AutoGluon: out/ag_tpf). Minority class: the
TRAIN class with the fewest rows. Per task: minority-class recall and F1, and balanced accuracy; per-dataset means,
HiCLE minus AutoGluon, 95% percentile bootstrap over datasets (5,000 draws, seed 20261120), Wilcoxon. Subsets: all,
imbalanced (minority share of TRAIN below 10%), and multiclass. Output ws/minoritas.txt and tables/tab_minority.tex."""
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("HICLE_METRIK", "macro"); os.environ.setdefault("MODE", "lokal"); os.environ.setdefault("HICLE_REGEN", "regen_macro")
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent))
import numpy as np  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score  # noqa: E402
import regen_lokal as RL  # noqa: E402

OUT = H.parent / "../outputs/tables/tab_minority.tex"
rows = [r for r in csv.DictReader(open(H.parent / "regen_macro/per_task.csv")) if r["round"] in ("29", "f4") and r["dataset"] != "dsadc"]
per = []
for r in rows:
    t = r["task"]; sname = next(s for s in RL.WORK if (RL.work(s, r["round"]) / "zoo" / t).is_dir()); W = RL.work(sname, r["round"])
    mem = r["main_members"].split("+"); Z = {k: np.load(W / "zoo" / t / f"{k}.npz") for k in mem}; z0 = Z[mem[0]]
    c, ytr, yte = z0["classes"], z0["y_train"], z0["y_test"]
    P = sum(Z[k]["test"] for k in mem) / len(mem); yh = c[P.argmax(1)]
    a = np.load(W / "out" / "ag_tpf" / f"{t}.npz", allow_pickle=True); ya = a["classes"][a["prob"].argmax(1)]
    assert np.array_equal(a["y"], yte)
    cls, cnt = np.unique(ytr, return_counts=True); mino = cls[cnt.argmin()]; share = cnt.min() / cnt.sum()
    def m(yp):
        return (100 * recall_score(yte, yp, labels=[mino], average="macro", zero_division=0),
                100 * f1_score(yte, yp, labels=[mino], average="macro", zero_division=0), 100 * balanced_accuracy_score(yte, yp))
    per.append(dict(dataset=r["dataset"], share=share, k=len(cls), h=m(yh), a=m(ya)))


def summ(sel, j):
    by = defaultdict(list)
    for p in per:
        if sel(p):
            by[p["dataset"]].append(p["h"][j] - p["a"][j])
    x = np.array([np.mean(v) for v in by.values()]); rng = np.random.default_rng(20261120); bm = [rng.choice(x, len(x)).mean() for _ in range(5000)]
    return len(x), x.mean(), np.quantile(bm, .025), np.quantile(bm, .975), (x > 0).sum(), wilcoxon(x).pvalue if len(x) > 5 else float("nan")


SUB = [("all datasets", lambda p: True), ("imbalanced (minority below 10\\%)", lambda p: p["share"] < .10), ("multiclass", lambda p: p["k"] > 2)]
MET = [("minority-class recall", 0), ("minority-class F1", 1), ("balanced accuracy", 2)]
lines = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrcrr@{}}", r"\toprule", r"Measure & Subset & $n$ & Mean & 95\% interval & Pos. & $p_{\mathrm W}$ \\", r"\midrule"]
txt = []
for mn, j in MET:
    for sn, sel in SUB:
        n, mu, lo, hi, pos, p = summ(sel, j)
        lines.append(f"{mn} & {sn} & {n} & ${mu:+.2f}$ & $[{lo:+.2f}, {hi:+.2f}]$ & {pos} & {p:.4f} \\\\")
        txt.append(f"{mn} | {sn}: n={n} mean={mu:+.2f} [{lo:+.2f},{hi:+.2f}] pos={pos} p={p:.4f}")
lines += [r"\bottomrule", r"\end{tabular*}"]
OUT.write_text("\n".join(lines) + "\n"); (H / "minoritas.txt").write_text("\n".join(txt) + "\n"); print("\n".join(txt))
