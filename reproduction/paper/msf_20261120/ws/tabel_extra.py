"""Table of the window-length, raw-window, pool-size, inner-fold, and four-scale network checks on the 142 development tasks
(80 new-unit tasks for inner folds; ws/hasil): mean over 29 datasets of the per-dataset difference, 95% percentile bootstrap (10,000 draws, seed 1),
datasets with a positive value. Output outputs/tables/tab_sens_extra.tex."""
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
OUT = H.parent / "../outputs/tables/tab_sens_extra.tex"
L = lambda k: {json.loads(open(f).read())["task"]: json.loads(open(f).read()) for f in glob.glob(str(H / "hasil" / k / "*.json"))}  # noqa: E731
W = {k: L(k) for k in ("W0", "W1", "W2", "W3")}; R = L("R20"); D = L("D4"); X = {k: L(k) for k in ("L10", "S5", "F5", "F10")}


def row(lab, pairs):
    by = defaultdict(list)
    for ds, v in pairs:
        by[ds].append(v)
    x = np.array([np.mean(a) for a in by.values()]); b = np.random.default_rng(1).choice(x, (10000, len(x))).mean(1)
    return f"{lab} & ${x.mean():+.2f}$ & $[{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]$ & {(x > 0).sum()}/{len(x)} \\\\"


lines = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccc@{}}", r"\toprule", r"Contrast (macro-F1 points) & Mean & 95\% interval & Positive \\", r"\midrule",
         r"\multicolumn{4}{@{}l}{\emph{Window lengths $w_{\mathrm r}$ / $(w_1,w_2,w_3)$ / $w_{\mathrm h}$, minus defaults 5 / (5, 20, 80) / 160}} \\"]
for k, lab in (("W1", "halved: 3 / (3, 10, 40) / 80"), ("W2", "doubled: 10 / (10, 40, 160) / 320"), ("W3", "10 / (10, 20, 50) / 150")):
    lines.append(row(lab, [(W[k][t]["dataset"], W[k][t]["f1"] - W["W0"][t]["f1"]) for t in W["W0"]]))
lines.append(r"\multicolumn{4}{@{}l}{\emph{State-window count, minus three windows (5, 20, 80)}} \\")
N = {k: L(k) for k in ("N1", "N2", "N4")}
for k, lab in (("N1", "one window (20)"), ("N2", "two windows (5, 20)"), ("N4", "four windows (5, 20, 80, 320)")):
    lines.append(row(lab, [(N[k][t]["dataset"], N[k][t]["f1"] - W["W0"][t]["f1"]) for t in W["W0"]]))
lines.append(r"\multicolumn{4}{@{}l}{\emph{Raw sliding window}} \\")
lines.append(row("HiCLE minus HiCLE rule on a raw 20-row window", [(R[t]["dataset"], W["W0"][t]["f1"] - R[t]["f1"]) for t in R]))
lines.append(r"\multicolumn{4}{@{}l}{\emph{Larger pools, minus four scales by seven learners}} \\")
lines.append(row("learners: seven plus MLP, SVM, and kNN (40 candidates)", [(X["L10"][t]["dataset"], X["L10"][t]["f1"] - W["W0"][t]["f1"]) for t in X["L10"]]))
lines.append(row("scales: four plus 20 raw previous rows (35 candidates)", [(X["S5"][t]["dataset"], X["S5"][t]["f1"] - W["W0"][t]["f1"]) for t in X["S5"]]))
lines.append(r"\multicolumn{4}{@{}l}{\emph{Inner unit-withholding folds on new-unit tasks, minus $k=3$}} \\")
for k, lab in (("F5", "$k=5$ unit-withholding folds"), ("F10", "$k=10$ unit-withholding folds")):
    lines.append(row(lab, [(X[k][t]["dataset"], X[k][t]["f1"] - W["W0"][t]["f1"]) for t in X[k]]))
lines.append(r"\multicolumn{4}{@{}l}{\emph{Networks with four context scales in the static branch}} \\")
for a, n in (("gru", "GRU"), ("lstm", "LSTM"), ("bigru", "BiGRU"), ("bilstm", "BiLSTM"), ("transformer", "Transformer")):
    lines.append(row(f"{n}: four scales minus short-context input", [(d["dataset"], d["results"][f"{a}|hybrid4"]["test"] - d["results"][f"{a}|hybrid"]["test"]) for d in D.values()]))
for a, n in (("gru", "GRU"), ("lstm", "LSTM"), ("bigru", "BiGRU"), ("bilstm", "BiLSTM"), ("transformer", "Transformer")):
    lines.append(row(f"HiCLE minus {n} with four scales", [(D[t]["dataset"], W["W0"][t]["f1"] - D[t]["results"][f"{a}|hybrid4"]["test"]) for t in D]))
lines.append(r"\multicolumn{4}{@{}l}{\emph{Scale design, minus published four scales}} \\")
K = {k: L(k) for k in ("K1", "K5", "KR")}
for k, lab in (("K1", "one scale holding groups (1) to (6)"), ("K5", "four scales plus a fifth of groups (1), (4), (5), (6)"),
               ("KR", "four scales of published sizes, columns drawn at random")):
    lines.append(row(lab, [(K[k][t]["dataset"], K[k][t]["f1"] - W["W0"][t]["f1"]) for t in K[k]]))
lines.append(r"\multicolumn{4}{@{}l}{\emph{Feature group removed from every scale, minus published scales}} \\")
G = {k: L(k) for k in ("G2", "G3", "G4", "R2", "R5", "T2", "T6")}
for k, lab in (("G2", "without group (2) and its rolling context"), ("G3", "without group (3)"), ("G4", "without group (4)"),
               ("R2", "group (3) with mean and change only"), ("R5", "group (3) plus minimum and maximum"),
               ("T2", r"group (4) with mean $|\rho_{jk}|$ and eigenvalue ratio only"),
               ("T6", r"group (4) plus minimum $|\rho_{jk}|$ and $\lambda_2/\lambda_3$")):
    lines.append(row(lab, [(G[k][t]["dataset"], G[k][t]["f1"] - W["W0"][t]["f1"]) for t in G[k]]))
# Design-stage ablation (earlier development report, 19 November 2026): seven development datasets x five splits, one learner
# per row, short-context block only; means over datasets with 5,000 bootstrap draws, positives from its per-dataset table.
lines.append(r"\multicolumn{4}{@{}l}{\emph{Design-stage ablation, seven development datasets, one learner and one feature block}} \\")
for lab, m, lo, hi, pos in (("group (3) added to raw values (1), HGB", "+1.35", "+0.17", "+3.13", "5/7"),
                            ("group (3) added to raw values (1), TabPFN", "+1.75", "-0.39", "+4.70", "5/7"),
                            ("group (4) added to groups (1) to (3), HGB", "+1.38", "+0.37", "+2.47", "4/7"),
                            ("group (4) added to groups (1) to (3), TabPFN", "+1.09", "+0.34", "+2.06", "6/7"),
                            ("group (2) added to raw values (1), HGB", "-0.13", "-0.39", "+0.11", "3/7"),
                            ("group (2) added to raw values (1), TabPFN", "+0.45", "+0.12", "+0.81", "4/7")):
    lines.append(f"{lab} & ${m}$ & $[{lo}, {hi}]$ & {pos} \\\\")
lines += [r"\bottomrule", r"\end{tabular*}"]
OUT.write_text("\n".join(lines) + "\n"); print("\n".join(lines))
