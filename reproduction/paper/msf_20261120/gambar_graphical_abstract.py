"""Graphical abstract of the DAJ manuscript: "Same opportunity, different realized gains". Waterfall of the
opportunity-regret-aggregation decomposition (Proposition 3) for the new-unit factorial, splits 0-4 (16 datasets, 80
tasks), short context -> four scales, under random-row and unit-withholding validation; dataset means from
<HICLE_REGEN>/teori_per_task.csv (default regen_macro, the manuscript metric; HICLE_METRIK=mixed with regen_lokal gives the earlier mixed F1 rule). Elsevier graphical-abstract aspect (2.5:1).
Usage: python gambar_graphical_abstract.py <output folder>"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

R = Path(__file__).resolve().parent; OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "../outputs/figures"
REGEN = os.environ.get("HICLE_REGEN", "regen_macro"); METRIC = "F1" if os.environ.get("HICLE_METRIK") == "mixed" else "macro-F1"
d = pd.read_csv(R / REGEN / "teori_per_task.csv", dtype={"round": str})
keep = d["round"].isin(["29", "f4"]) & (d.dataset != "dsadc") & (d.pair == "short->four")
r = d[keep & (d.regime == "random")]; a = d[keep & (d.regime == "aligned") & d.task.isin(r.task)]
m = lambda g, k: g.groupby("dataset", sort=False)[k].mean().mean()
V = {"Random-row folds": (m(r, "G"), m(r, "dR"), m(r, "dB"), m(r, "dT")), "Unit-withholding folds": (m(a, "G"), m(a, "dR"), m(a, "dB"), m(a, "dT"))}
INK, GRID = "#2F3B3D", "#E6ECEC"; C = {"G": "#7FA7A3", "R": "#C9A27E", "B": "#9DB38A", "T": "#5E7F95"}
plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans", "axes.edgecolor": "#A9B6B5", "axes.linewidth": 0.6, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.44), sharey=True)
for ax, (title, (G, dR, dB, dT)) in zip(axes, V.items()):
    steps = [("Opportunity\n$G$", 0, G, C["G"]), ("Selection regret\n$-\\Delta R$", G, G - dR, C["R"]), ("Aggregation\n$+\\Delta B$", G - dR, G - dR + dB, C["B"]), ("Realized gain\n$\\Delta T$", 0, dT, C["T"])]
    for i, (lab, lo, hi, col) in enumerate(steps):
        ax.bar(i, hi - lo, bottom=lo, width=0.58, color=col, alpha=0.85, edgecolor="white", linewidth=1.2, zorder=2)
        v = hi - lo if i < 3 else hi; ax.text(i, max(lo, hi) + 0.12, f"{v:+.2f}".replace("-", "\u2212"), ha="center", va="bottom", fontsize=8.5, color=INK)
        if i < 2:
            ax.plot([i + 0.29, i + 0.71], [hi, hi], color="#9AA7A6", lw=0.8, ls=":", zorder=1)
    ax.axhline(0, color="#8C9A99", lw=0.8); ax.set_xticks(range(4)); ax.set_xticklabels([s[0] for s in steps], fontsize=7.6, color=INK)
    ax.set_title(title, fontsize=9.5, color=INK, pad=6, fontweight="bold"); ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
lo = min(0, min(min(v[3], v[0] - v[1]) for v in V.values())); hi = max(max(v[0], v[0] - v[1] + v[2], v[3]) for v in V.values())
axes[0].set_ylabel(f"{METRIC} points (four scales minus short context)", fontsize=7.8, color=INK); axes[0].set_ylim(lo - 0.6, hi + 0.7)
fig.suptitle("Same opportunity, different realized gains: predictive history need not be transferable history", fontsize=9.6, color=INK, y=0.995)
fig.text(0.5, 0.005, "New units, splits 0\u20134 (16 datasets): candidate TEST predictions stay fixed, so opportunity G is identical under both validation schemes.\nInteraction recurs at splits 5\u20139, where aggregation accounts for a larger share.", ha="center", fontsize=7.0, color="#5A6766")
fig.tight_layout(rect=(0, 0.07, 1, 0.94)); OUT.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"graphical_abstract.{ext}", dpi=300 if ext == "png" else None)
print({k: [round(x, 2) for x in v] for k, v in V.items()})
