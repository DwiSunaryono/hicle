"""Table bodies (booktabs) for the theory integration, from regen_lokal/teori_per_task.csv: the validation-expansion
interaction split into selection-regret and aggregation terms (new units, short -> four scales), and the terms of the
opportunity-regret-aggregation decomposition per pool pair and protocol (deployment-aligned validation). Dataset means,
bootstrap over datasets (5000 draws, seed 20261120, dataset order of first appearance). Output ../outputs/tables_step/.
Usage: python tabel_teori.py"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import os
R = Path(__file__).resolve().parent; OUT = Path(os.environ.get("TABEL_OUT", R / "../outputs/tables_step")); OUT.mkdir(parents=True, exist_ok=True)


def boot(x):
    rng = np.random.default_rng(20261120); b = [rng.choice(x, len(x)).mean() for _ in range(5000)]
    return np.quantile(b, .025), np.quantile(b, .975)


def cell(v, ds, p=False):
    x = v.groupby(ds, sort=False).mean().values; lo, hi = boot(x)
    s = f"${x.mean():+.2f}$ $[{lo:+.2f}, {hi:+.2f}]$"
    return s + (f", $p={wilcoxon(x).pvalue:.3f}$" if p else ""), x


if __name__ == "__main__":
    d = pd.read_csv(R / os.environ.get("HICLE_REGEN", "regen_lokal") / "teori_per_task.csv", dtype={"round": str})
    L = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule", r"\textbf{Block} & \textbf{Interaction} $I$ & \textbf{Selection term} & \textbf{Aggregation term} & \textbf{Share, selection} \\", r"\midrule"]
    for lab, keep in (("Splits 0--4", d["round"].isin(["29", "f4"]) & (d.dataset != "dsadc")), ("Splits 5--9", d["round"] == "s59")):
        r = d[keep & (d.pair == "short->four") & (d.regime == "random")].set_index("task"); a = d[keep & (d.pair == "short->four") & (d.regime == "aligned")].set_index("task").loc[r.index]
        I = a.dT - r.dT; sel = r.dR - a.dR; agg = a.dB - r.dB
        ci, xi = cell(I, r.dataset); cs, xs = cell(sel, r.dataset, True); ca, xa = cell(agg, r.dataset, True)
        L.append(f"{lab} ({r.dataset.nunique()} datasets) & {ci} & {cs} & {ca} & {xs.mean() / xi.mean():.2f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]; (OUT / "tab_interaction_decomposition.tex").write_text("\n".join(L) + "\n")
    h = d[d["round"].isin(["29", "f4"]) & (d.dataset != "dsadc") & (d.regime == "aligned")]
    L = [r"\begin{tabular}{@{}llcccccc@{}}", r"\toprule", r"\textbf{Pools} & \textbf{Subset} & $\Delta T$ & $G$ & $\Delta R$ & $\Delta B$ & $G^{\mathrm{cx}}$ & \textbf{Reversals} \\", r"\midrule"]
    for pair, lab in (("short->four", r"short $\subset$ four"), ("three->four", r"short, long, joint $\subset$ four")):
        for prot, pl in (("all", "all"), ("unit", "new units"), ("time", "later periods")):
            g = h[(h.pair == pair) & ((h.protocol == prot) if prot != "all" else True)]
            cs = [cell(g[k], g.dataset)[0].split(" $[")[0] for k in ("dT", "G", "dR", "dB", "G_cx")]
            L.append(f"{lab if prot == 'all' else ''} & {pl} & " + " & ".join(cs) + f" & {int(g.reversal.sum())}/{int(g.changed.sum())} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]; (OUT / "tab_decomposition_terms.tex").write_text("\n".join(L) + "\n")
    print((OUT / "tab_interaction_decomposition.tex").read_text()); print((OUT / "tab_decomposition_terms.tex").read_text())
