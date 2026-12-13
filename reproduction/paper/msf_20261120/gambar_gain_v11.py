"""Figure 5 in the style of fig_gain_v3: one column per deep comparator, each with its strongest input (20 previous rows
with short-context features): (a) LSTM, (b) GRU, (c) the deep configuration selected by OOF F1 among all 30. The
one-direction models are shown because they leave a smaller gap than BiLSTM and BiGRU in five of six input settings
(one tie); bidirectional rows stay in the supplemental table. Pairing, seed averaging and bootstrap as gambar_gain_v7.
Output: <out.pdf> (default: ../outputs/figures/fig_gain_v11.pdf) plus a .png and an audit .json."""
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
EX = H / "extension_seed_deep_20261130" / "eval"
SEED = defaultdict(dict); PROT = {}
for r in csv.DictReader(open(EX / "seed_per_task.csv")):
    SEED[r["task"]][r["seed_base"]] = float(r["f1"]); PROT[r["task"]] = r["protocol"]
DEEP = defaultdict(lambda: defaultdict(dict)); OOF = defaultdict(dict)
for f in ("deep_per_task.csv", "deep_rnn_per_task.csv"):
    for r in csv.DictReader(open(EX / f)):
        if r["predictor"] != "dl_selected":
            DEEP[r["predictor"]][r["task"]][r["seed_base"]] = float(r["test_f1"]); OOF[(r["task"], r["seed_base"])][r["predictor"]] = (float(r["oof_f1"]), float(r["test_f1"]))
for (t, sb), v in OOF.items():   # best of 30 by pooled OOF F1, as eval/deep_rnn_contrasts.csv
    DEEP["all30_selected"][t][sb] = max(v.values(), key=lambda x: x[0])[1]
ORDER = [r["task_id"] for r in csv.DictReader(open(EX.parent / "tasks.csv"))]


def rows_of(b):
    """(dataset, protocol, comparator F1, gain) per task in task-list order; F1 and gain averaged over three seeds."""
    d = DEEP[b]
    return [(t.rsplit("_o", 1)[0], PROT[t], np.mean(list(d[t].values())), np.mean([SEED[t][s] - d[t][s] for s in d[t]])) for t in ORDER if t in d]
COMP = [("lstm|hybrid", "LSTM"), ("gru|hybrid", "GRU"), ("all30_selected", "deep configuration selected by OOF F1")]
N = len(COMP); TOP, BOT = "abcdefgh"[:N], "abcdefgh"[N:2 * N]
UNIT, TIME, ZERO = "#2E8B87", "#D9785B", "#8A8A8A"   # teal and coral, distinct from the FDE blue and orange
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
fig = plt.figure(figsize=(7.2, 5.6))
sf_top, sf_bot = fig.subfigures(2, 1, height_ratios=[1.0, 1.0], hspace=0.0)
ax = np.array([sf_top.subplots(1, N), sf_bot.subplots(1, N)])
YL = (-10, 41); YT = [-10, 0, 10, 20, 30, 40]; YTL = ["≤−10", "0", "10", "20", "30", "≥40"]; audit = {}
for j, (b, name) in enumerate(COMP):
    gain, level, prot = defaultdict(list), defaultdict(list), {}; R = rows_of(b)
    for d_, p_, c_, x_ in R:
        gain[d_].append(x_); level[d_].append(c_); prot[d_] = p_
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
    a = ax[1, j]; tasks = {p: np.array([x_ for _, p_, _, x_ in R if p_ == p]) for p in ("unit", "time")}
    a.axhspan(YL[0], 0, color="#B9A6A6", alpha=0.12, lw=0)
    if j == 0:
        a.text(0.97, 0.92, "HiCLE better", transform=a.transAxes, ha="right", fontsize=6.5, color="#2B6B66")
        a.text(0.97, 0.04, "HiCLE worse", transform=a.transAxes, ha="right", fontsize=6.5, color="#9A6466")
    bins = np.arange(YL[0], YL[1] + 1, 2)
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
out = sys.argv[1] if len(sys.argv) > 1 else str(H / "../outputs" / "figures" / "fig_gain_v11.pdf")
fig.savefig(out, bbox_inches="tight"); fig.savefig(out.replace(".pdf", ".png"), dpi=170, bbox_inches="tight")
json.dump(audit, open(out.replace(".pdf", "_audit.json"), "w"), indent=1)
print(json.dumps(audit, indent=1))
