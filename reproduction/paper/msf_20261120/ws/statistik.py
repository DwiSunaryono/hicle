"""Hypothesis tests of Section 4 (Results, statistical analysis): per-dataset paired differences, Wilcoxon signed-rank
test (primary), paired t-test (check), Holm adjustment within the families of Section 3.7, 95% percentile bootstrap
interval (5,000 draws, seed 20261120, as in regen_lokal), standard deviation over datasets.
  H0: beta_12 = 0 (interaction of Eq. factorial-model; I_d = 4 beta_12,d), development and retest rounds, unadjusted;
  H0: theta_c = 0 for every comparator and design control on the pooled 34 datasets;
  network and kernel families are summarized from extension_seed_deep_20261130/eval_macro (Wilcoxon, Holm).
Output ws/statistik.txt and outputs/tables/tab_stats.tex. Usage: python ws/statistik.py"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import ttest_1samp, wilcoxon

R = Path(__file__).resolve().parents[1]
OUT = R / "../outputs/tables/tab_stats.tex"
rows = list(csv.DictReader(open(R / "regen_macro/per_task.csv")))


def per_dataset(keep, fn):
    by = defaultdict(list)
    for r in rows:
        if keep(r):
            v = fn(r)
            if v is not None:
                by[r["dataset"]].append(v)
    return np.array([np.mean(v) for v in by.values()])


def boot(x):
    rng = np.random.default_rng(20261120); bm = [rng.choice(x, len(x)).mean() for _ in range(5000)]
    return np.quantile(bm, .025), np.quantile(bm, .975)


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for i, k in enumerate(order):
        run = max(run, (len(ps) - i) * ps[k]); adj[k] = min(1, run)
    return adj


def summary(x):
    lo, hi = boot(x)
    return dict(n=len(x), mean=x.mean(), sd=x.std(ddof=1), lo=lo, hi=hi, pos=int((x > 0).sum()),
                pw=float(wilcoxon(x).pvalue), pt=float(ttest_1samp(x, 0).pvalue))


pooled = lambda r: r["round"] in ("29", "f4") and r["dataset"] != "dsadc"  # noqa: E731
num = lambda r, k: float(r[k]) if r[k] not in ("", None) else None  # noqa: E731
inter = lambda r: (num(r, "D") - num(r, "B")) - (num(r, "C") - num(r, "A")) if r["A"] else None  # noqa: E731  (data file: B = blk P0, C = rnd P1)
blocks = []
blocks.append(("Interaction, $H_0\\colon\\beta_{12}=0$ (unadjusted)",
               [("development round", summary(per_dataset(lambda r: r["round"] == "29", inter)), None),
                ("retest round", summary(per_dataset(lambda r: r["round"] == "s59", inter)), None)]))
fam = [("AutoGluon with TabPFN-3", "ag_tpf"), ("AutoGluon, short features", "ag_short"), ("AutoGluon, grouped bagging", "ag_grp"), ("multi-scale TabPFN fusion", "v2_tpf")]
ss = [summary(per_dataset(pooled, lambda r, k=k: None if num(r, k) is None else num(r, "main") - num(r, k))) for _, k in fam]
ph = holm(np.array([s["pw"] for s in ss])); blocks.append(("Comparators, $H_0\\colon\\theta_c=0$ (Holm, family of four)", [(n, s, p) for (n, _), s, p in zip(fam, ss, ph)]))
ctl = [("selected single pair", "selected"), ("five within the selected scale (S1)", "S1"), ("best five within one scale (S2)", "S2"), ("fixed joint scale with HGB", "fixed")]
ss = [summary(per_dataset(pooled, lambda r, k=k: num(r, "main") - num(r, k))) for _, k in ctl]
ph = holm(np.array([s["pw"] for s in ss])); blocks.append(("Design controls, $H_0\\colon\\theta_c=0$ (Holm, family of four)", [(n, s, p) for (n, _), s, p in zip(ctl, ss, ph)]))
E = R / "extension_seed_deep_20261130/eval_macro"
fams = []
for lab, f in (("GRU and Transformer (family of 7)", "deep_contrasts.csv"), ("LSTM, BiGRU, BiLSTM (family of 10)", "deep_rnn_contrasts.csv"),
               ("convolution kernels (family of 10)", "kernel_contrasts.csv"), ("MiniRocket (family of 3)", "rocket_contrasts.csv")):
    c = [r for r in csv.DictReader(open(E / f)) if r["subset"] == "all" and r["p_holm"] != ""]
    fams.append((lab, len(c), min(float(r["mean"]) for r in c), max(float(r["mean"]) for r in c), min(float(r["lo"]) for r in c),
                 max(float(r["p_holm"]) for r in c), sum(float(r["p_holm"]) < 0.05 for r in c)))
fmt_p = lambda p: "$<10^{-4}$" if p < 1e-4 else f"{p:.4f}" if p < 0.01 else f"{p:.3f}"  # noqa: E731
lines = [r"\begin{tabular}{@{}lrrrcrrr@{}}", r"\toprule",
         r"Contrast & $n$ & Mean & SD & 95\% interval & Pos. & $p_{\mathrm{W}}$ & $p_{t}$ \\", r"\midrule"]
txt = []
for head, items in blocks:
    lines.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{{head}}}}} \\")
    for n, s, p in items:
        pw = s["pw"] if p is None else p
        lines.append(f"{n} & {s['n']} & ${s['mean']:+.2f}$ & {s['sd']:.2f} & $[{s['lo']:+.2f}, {s['hi']:+.2f}]$ & {s['pos']} & {fmt_p(pw)} & {fmt_p(s['pt'])} \\\\")
        txt.append(f"{head} | {n}: n={s['n']} mean={s['mean']:+.2f} sd={s['sd']:.2f} CI=[{s['lo']:+.2f},{s['hi']:+.2f}] pos={s['pos']} pW={s['pw']:.5f} pHolm={'' if p is None else f'{p:.5f}'} pt={s['pt']:.5f}")
lines.append(r"\multicolumn{8}{@{}l}{\emph{Network and kernel families, $H_0\colon\theta_c=0$ (Holm within family); range over members}} \\")
for lab, k, mlo, mhi, lb, pmax, nrej in fams:
    lines.append(f"{lab} & 34 & ${mlo:+.2f}$ to ${mhi:+.2f}$ & -- & lower $\\ge {lb:+.2f}$ & -- & {"" if pmax < 1e-4 else "$\\le$ "}{fmt_p(pmax)} & -- \\\\")
    txt.append(f"{lab}: k={k} means {mlo:+.2f}..{mhi:+.2f} min lower bound {lb:+.2f} max pHolm {pmax:.5f} rejected {nrej}/{k}")
lines += [r"\bottomrule", r"\end{tabular}"]
OUT.write_text("\n".join(lines) + "\n"); (Path(__file__).with_name("statistik.txt")).write_text("\n".join(txt) + "\n"); print("\n".join(txt))
