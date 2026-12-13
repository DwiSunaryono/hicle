"""Figure 4 in the style of fig_gain_v3, one column per comparator of the AutoGluon family (with TabPFN-3, without TabPFN-3,
with blocked bagging): per-dataset gain of HiCLE as a function of the comparator's own F1 (top row), and the
distribution of task-level gains split by protocol (bottom row). Layout and style follow Figure 2 of the
FDE manuscript. Data: versi_utama/per_task.csv, pooled 34 (splits 0-4 + F3 and F4, without dsadc), the same rows and
bootstrap (5000 draws, fresh generator with seed 20261120 per contrast) as Table 2.
Output: <out.pdf> (default: ../outputs/figures/fig_gain_v10.pdf) plus a .png and an audit .json."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

H = Path(__file__).resolve().parent
ROWS = [r for r in csv.DictReader(open(H / "versi_utama" / "per_task.csv")) if r["round"] in ("29", "f4") and r["dataset"] != "dsadc"]
COMP = [("ag_tpf", "AutoGluon with TabPFN-3"), ("ag_short", "AutoGluon without TabPFN-3"), ("ag_grp", "AutoGluon with blocked bagging")]
N = len(COMP); TOP, BOT = "abcdefgh"[:N], "abcdefgh"[N:2 * N]
UNIT, TIME, ZERO = "#2E8B87", "#D9785B", "#8A8A8A"   # teal and coral, distinct from the FDE blue and orange
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
fig = plt.figure(figsize=(7.2, 5.6))
sf_top, sf_bot = fig.subfigures(2, 1, height_ratios=[1.0, 1.0], hspace=0.0)
ax = np.array([sf_top.subplots(1, N), sf_bot.subplots(1, N)])
YL = (-10, 21); YT = [-10, -5, 0, 5, 10, 15, 20]; YTL = ["≤−10", "−5", "0", "5", "10", "15", "≥20"]; audit = {}
for j, (b, name) in enumerate(COMP):
    gain, level, prot = defaultdict(list), defaultdict(list), {}
    for r in ROWS:
        if r[b] not in ("", "None", "nan"):
            gain[r["dataset"]].append(float(r["main"]) - float(r[b])); level[r["dataset"]].append(float(r[b])); prot[r["dataset"]] = r["protocol"]
    ds = list(gain); m = np.array([np.mean(gain[d]) for d in ds]); lv = np.array([np.mean(level[d]) for d in ds])
    rng = np.random.default_rng(20261120); bm = [rng.choice(m, len(m)).mean() for _ in range(5000)]   # as Table 2
    lo, hi = np.quantile(bm, [.025, .975]); rho = spearmanr(lv, m)
    # (a-b) per-dataset gain against the comparator's own F1
    a = ax[0, j]
    a.axhspan(YL[0], 0, color="#B9A6A6", alpha=0.12, lw=0)
    for d, x, y in zip(ds, lv, m):
        u = prot[d] == "unit"
        a.scatter(x, y, s=18, marker="o" if u else "^", lw=0.4, facecolor=UNIT if u else TIME, edgecolor="white", alpha=0.9, zorder=3)
    a.axhline(0, color=ZERO, lw=0.7)
    a.set_ylim(*YL); a.set_yticks(YT, YTL); a.set_xlim(40, 100)
    a.set_xlabel("F1 of the comparator (%)", fontsize=7.5)
    if j == 0:   # the meaning of both sides is the same in every panel, so it is labelled once per row
        a.text(0.03, 0.92, "HiCLE better", transform=a.transAxes, fontsize=6.5, color="#2B6B66")
        a.text(0.03, 0.04, "HiCLE worse", transform=a.transAxes, fontsize=6.5, color="#9A6466")
        a.set_ylabel("HiCLE minus comparator,\nper dataset (pp)")
    a.text(0.5, -0.30, f"({TOP[j]}) vs {name}\nmean gain {m.mean():+.2f} pp [{lo:+.2f}, {hi:+.2f}]\n"
           f"higher on {int((m > 0).sum())} of {len(m)} datasets", transform=a.transAxes, ha="center", va="top", fontsize=6.6)
    # (c-d) task-level gains split by protocol, sharing the gain axis with the panel above
    a = ax[1, j]; tasks = {p: np.array([float(r["main"]) - float(r[b]) for r in ROWS if r["protocol"] == p and r[b] not in ("", "None", "nan")]) for p in ("unit", "time")}
    a.axhspan(YL[0], 0, color="#B9A6A6", alpha=0.12, lw=0)
    if j == 0:
        a.text(0.97, 0.92, "HiCLE better", transform=a.transAxes, ha="right", fontsize=6.5, color="#2B6B66")
        a.text(0.97, 0.04, "HiCLE worse", transform=a.transAxes, ha="right", fontsize=6.5, color="#9A6466")
    bins = np.arange(YL[0], YL[1] + 1, 1)
    for p, c in (("time", TIME), ("unit", UNIT)):
        v = np.clip(tasks[p], YL[0] + 0.01, YL[1] - 0.01)   # tasks outside the range fall in the end bins, labelled as such
        a.hist(v, bins=bins, orientation="horizontal", color=c, alpha=0.30, lw=0)
        a.hist(v, bins=bins, orientation="horizontal", histtype="step", color=c, lw=1.1)
        a.axhline(tasks[p].mean(), color=c, lw=0.9, ls=(0, (2, 2)))
    a.axhline(0, color=ZERO, lw=0.7); a.set_ylim(*YL); a.set_yticks(YT, YTL); a.set_xlabel("Number of tasks", fontsize=7.5)
    a.xaxis.set_major_locator(MaxNLocator(integer=True))
    if j == 0:
        a.set_ylabel("HiCLE minus comparator,\nper task (pp)")
    a.text(0.5, -0.30, f"({BOT[j]}) vs {name}\nnew units: {len(tasks['unit'])} tasks, mean {tasks['unit'].mean():+.2f} pp\n"
           f"new periods: {len(tasks['time'])} tasks, mean {tasks['time'].mean():+.2f} pp", transform=a.transAxes, ha="center", va="top", fontsize=6.6)
    audit[b] = dict(n_datasets=len(m), mean=round(float(m.mean()), 2), lo=round(float(lo), 2), hi=round(float(hi), 2), positive=int((m > 0).sum()),
                    clipped_datasets=[d for d, y in zip(ds, m) if y > YL[1] - 0.5 or y < YL[0]], spearman_rho=round(float(rho.statistic), 3), spearman_p=round(float(rho.pvalue), 4),
                    tasks={p: dict(n=len(v), mean=round(float(v.mean()), 2), clipped=int(((v > YL[1]) | (v < YL[0])).sum())) for p, v in tasks.items()})
leg_top = [Line2D([0], [0], marker="o", ls="", mfc=UNIT, mec="white", ms=6, label="dataset tested on new units"),
           Line2D([0], [0], marker="^", ls="", mfc=TIME, mec="white", ms=6, label="dataset tested on new periods")]
leg_bot = [Line2D([0], [0], color=UNIT, lw=1.4, label="tasks on new units"), Line2D([0], [0], color=TIME, lw=1.4, label="tasks on new periods"),
           Line2D([0], [0], color="#555555", lw=0.9, ls=(0, (2, 2)), label="mean")]
sf_top.legend(handles=leg_top, loc="upper center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.0))
sf_bot.legend(handles=leg_bot, loc="upper center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.0))
sf_top.subplots_adjust(left=0.11, right=0.98, top=0.90, bottom=0.36, wspace=0.30)
sf_bot.subplots_adjust(left=0.11, right=0.98, top=0.89, bottom=0.36, wspace=0.30)
out = sys.argv[1] if len(sys.argv) > 1 else str(H / "../outputs" / "figures" / "fig_gain_v10.pdf")
fig.savefig(out, bbox_inches="tight"); fig.savefig(out.replace(".pdf", ".png"), dpi=170, bbox_inches="tight")
json.dump(audit, open(out.replace(".pdf", "_audit.json"), "w"), indent=1)
print(json.dumps(audit, indent=1))
