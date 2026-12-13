"""Final cost table (article): absolute times on one host (host-A, AMD Ryzen 9
9950X, 60 GB, RTX 4080) for the 142 development tasks, from biaya_induk/hicle_biaya.json (ukur_biaya.py, corrected
pipeline) and biaya_induk/ag_biaya.json (AutoGluon + TabPFN-3, msf_ag.py, 300 s budget, 4 CPUs + 1 GPU, one task at a
time). Medians with interquartile range over all tasks, and a sensitivity without the seven tasks measured alone
(five Scania splits, adla_o0, alfa_o0). No ratio between HiCLE and AutoGluon is formed.
Output tables/tab_cost.tex in the DAJ manuscript and biaya_induk/ringkasan.txt. Usage: python tabel_biaya.py"""
import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent
H = {r["task"]: r for r in json.load(open(R / "biaya_induk/hicle_biaya.json"))}
A = {r["task"]: r for r in json.load(open(R / "biaya_induk/ag_biaya.json"))}
ALONE = {f"scaniac_o{k}" for k in range(5)} | {"adla_o0", "alfa_o0"}
assert set(H) == set(A) and len(H) == 142
ROWS = [("Feature construction, all scales", lambda r: r["feature_s"]),
        ("Fold-local statistics", lambda r: r["c3_fold_s"]),
        ("Inner-fold fits, 28 candidates", lambda r: r["oof_fit_s"] + r["oof_predict_s"]),
        ("Final fit, five members", lambda r: r["committee_refit_s"]),
        ("TEST prediction", lambda r: r["committee_predict_s"]),
        # the timing run also fitted all 28 candidates on TRAIN for the audit of Section S8; that step is not part of
        # the method, so the method time sums its own components
        ("Time per task", lambda r: r["feature_s"] + r["c3_fold_s"] + r["oof_fit_s"] + r["oof_predict_s"] + r["committee_refit_s"] + r["committee_predict_s"])]


def q(v):
    v = np.asarray(v); return np.median(v), np.quantile(v, .25), np.quantile(v, .75)


def fmt(x):
    return f"{x:.2f}" if x < 10 else f"{x:.0f}" if x >= 100 else f"{x:.1f}"


out = []; txt = []
for name, fn in ROWS + [("Fit within a 300 s budget", None)]:
    get = (lambda t: fn(H[t])) if fn else (lambda t: A[t]["fit_seconds"])
    m, lo, hi = q([get(t) for t in H]); m7, lo7, hi7 = q([get(t) for t in H if t not in ALONE])
    out.append(f"{name} & {fmt(m)} & [{fmt(lo)}, {fmt(hi)}] & {fmt(m7)} \\\\")
    txt.append(f"{name}: median {m:.3f} IQR [{lo:.3f}, {hi:.3f}] | without 7: {m7:.3f} [{lo7:.3f}, {hi7:.3f}]")
tot_h = sum(ROWS[-1][1](H[t]) for t in H) / 3600; tot_a = sum(A[t]["fit_seconds"] for t in A) / 3600
mx = max(H, key=lambda t: H[t]["wall_s"])
txt.append(f"sum of HiCLE wall time {tot_h:.2f} h; sum of AutoGluon fit {tot_a:.2f} h; largest HiCLE wall time {mx} {H[mx]['wall_s']:.0f} s")
tex = ("\\begin{tabular}{@{}lccc@{}}\n\\toprule\n\\textbf{Seconds per task} & \\textbf{Median} & \\textbf{IQR} & \\textbf{Without 7} \\\\\n\\midrule\n"
       + "\\multicolumn{4}{@{}l}{\\textit{HiCLE}} \\\\\n" + "\n".join(out[:6]) + "\n\\midrule\n\\multicolumn{4}{@{}l}{\\textit{AutoGluon + TabPFN-3}} \\\\\n" + out[6] + "\n\\bottomrule\n\\end{tabular}\n")
(R / "../outputs/tables/tab_cost.tex").write_text(tex)
(R / "biaya_induk/ringkasan.txt").write_text("\n".join(txt) + "\n")
print("\n".join(txt)); print(tex)
