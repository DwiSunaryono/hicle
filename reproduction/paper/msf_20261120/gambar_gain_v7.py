"""Gain figures over every comparator that HiCLE (working name TRACE-E) exceeds on the pooled 34 datasets: three AutoGluon pipelines, fifteen
GRU, LSTM, BiGRU, BiLSTM and Transformer configurations, and three deep configurations selected by OOF F1 (among the 12
GRU/Transformer, the 18 LSTM/BiGRU/BiLSTM, and all 30 configurations). Fusion stays in its own table.
  fig_gain_summary: mean gain with 95% bootstrap interval and datasets with a positive gain, grouped by family;
  fig_gain_dataset: per-dataset gain against the comparator's own F1, one panel per comparator;
  fig_gain_task:    per-task gain, split by protocol, one panel per comparator.
AutoGluon rows use the main version as in Table 2 (versi_utama/per_task.csv, pooled 34). Deep rows pair TRACE-E and the
baseline per task and learner seed over seeds 20118, 31337, 42421 and average the gains, as in the deep contrasts of the
supplemental table. Bootstrap over datasets: 5000 draws, fresh generator with seed 20261120 per contrast, datasets in
task-list order. Usage: python gambar_gain_v6.py [output folder] (default: ../outputs/figures)."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import matplotlib.patches
import numpy as np
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

H = Path(__file__).resolve().parent; EX = H / "extension_seed_deep_20261130" / "eval"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else H / "../outputs" / "figures"
ROWS = [r for r in csv.DictReader(open(H / "versi_utama" / "per_task.csv")) if r["round"] in ("29", "f4") and r["dataset"] != "dsadc"]
INPUTS = [("raw_short", "20 previous rows"), ("raw_long", "160 previous rows"), ("hybrid", "20 previous rows with short-context features")]
FAMILIES = [("AutoGluon", [("ag_tpf", "with TabPFN-3"), ("ag_short", "without TabPFN-3"), ("ag_grp", "with blocked bagging")]),
            *[(n, [(f"{a}|{k}", v) for k, v in INPUTS]) for a, n in (("gru", "GRU"), ("lstm", "LSTM"), ("bigru", "BiGRU"), ("bilstm", "BiLSTM"), ("transformer", "Transformer"))],
            ("Selected by OOF F1", [("dl_selected", "among 12 GRU and Transformer"), ("rnn_selected", "among 18 LSTM, BiGRU and BiLSTM"),
                                    ("all30_selected", "among all 30 deep configurations")])]
FAM_COLOR = {"AutoGluon": "#5B7FA6", "GRU": "#6E9C7E", "LSTM": "#4F8C8C", "BiGRU": "#93A866", "BiLSTM": "#B0896A",
             "Transformer": "#A1849E", "Selected by OOF F1": "#8C8C6E"}
UNIT, TIME, ZERO, NEG = "#4F7FA8", "#C98A2E", "#8A8A8A", "#B9A6A6"
YL = (-10, 41); YT = [-10, 0, 20, 40]; YTL = ["≤−10", "0", "20", "≥40"]
plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})

SEED = defaultdict(dict); PROT = {}
for r in csv.DictReader(open(EX / "seed_per_task.csv")):
    SEED[r["task"]][r["seed_base"]] = float(r["f1"]); PROT[r["task"]] = r["protocol"]
DEEP = defaultdict(lambda: defaultdict(dict))
for r in csv.DictReader(open(EX / "deep_per_task.csv")):
    DEEP[r["predictor"]][r["task"]][r["seed_base"]] = float(r["test_f1"])
OOF = defaultdict(dict)
for f, sel in (("deep_per_task.csv", "dl_selected"), ("deep_rnn_per_task.csv", "rnn_selected")):
    for r in csv.DictReader(open(EX / f)):
        p = sel if r["predictor"] == "dl_selected" else r["predictor"]
        if f.startswith("deep_rnn"):
            DEEP[p][r["task"]][r["seed_base"]] = float(r["test_f1"])
        if p != sel:
            OOF[(r["task"], r["seed_base"])][p] = (float(r["oof_f1"]), float(r["test_f1"]))
for (t, sb), v in OOF.items():   # best of 30 by pooled OOF F1, as eval/deep_rnn_contrasts.csv
    DEEP["all30_selected"][t][sb] = max(v.values(), key=lambda x: x[0])[1]
ORDER = [r["task_id"] for r in csv.DictReader(open(EX.parent / "tasks.csv"))]


def per_task(b):
    """(dataset, protocol, comparator F1, gain) per task; deep rows in task-list order, averaged over seeds."""
    if b in DEEP:
        d = DEEP[b]
        return [(t.rsplit("_o", 1)[0], PROT[t], np.mean(list(d[t].values())), np.mean([SEED[t][s] - d[t][s] for s in d[t]])) for t in ORDER if t in d]
    return [(r["dataset"], r["protocol"], float(r[b]), float(r["main"]) - float(r[b])) for r in ROWS if r[b] not in ("", "None", "nan")]


def per_dataset(rows):
    g, lv, pr = defaultdict(list), defaultdict(list), {}
    for d, p, c, x in rows:
        g[d].append(x); lv[d].append(c); pr[d] = p
    ds = list(g); m = np.array([np.mean(g[d]) for d in ds])
    rng = np.random.default_rng(20261120); bm = [rng.choice(m, len(m)).mean() for _ in range(5000)]
    lo, hi = np.quantile(bm, [.025, .975])
    return ds, m, np.array([np.mean(lv[d]) for d in ds]), [pr[d] for d in ds], lo, hi


COMPS = [(fam, b, name) for fam, cs in FAMILIES for b, name in cs]
STATS = {}
for fam, b, name in COMPS:
    rows = per_task(b); ds, m, lv, pr, lo, hi = per_dataset(rows); rho = spearmanr(lv, m)
    tk = {p: np.array([x for _, q, _, x in rows if q == p]) for p in ("unit", "time")}
    STATS[b] = dict(family=fam, label=name, n_datasets=len(m), mean=round(float(m.mean()), 2), lo=round(float(lo), 2), hi=round(float(hi), 2),
                    positive=int((m > 0).sum()), spearman_rho=round(float(rho.statistic), 3), spearman_p=round(float(rho.pvalue), 4),
                    clipped_datasets=[d for d, y in zip(ds, m) if y > YL[1] - 0.5 or y < YL[0]],
                    tasks={p: dict(n=len(v), mean=round(float(v.mean()), 2), positive=int((v > 0).sum()),
                                   clipped=int(((v > YL[1]) | (v < YL[0])).sum())) for p, v in tk.items()})
    STATS[b]["_rows"] = rows


def save(fig, name):
    f = OUT / f"{name}.pdf"; fig.savefig(f, bbox_inches="tight"); fig.savefig(f.with_suffix(".png"), dpi=170, bbox_inches="tight"); plt.close(fig)


# Summary: one row per comparator, grouped by family
fig, a = plt.subplots(figsize=(4.3, 6.0)); TR = a.get_yaxis_transform(); y = 0; ticks, labels = [], []
for fam, cs in FAMILIES:
    a.text(-0.01, y, fam, fontsize=7.5, fontweight="bold", ha="right", va="center", transform=a.get_yaxis_transform(), color=FAM_COLOR[fam])
    y += 1
    for b, name in cs:
        s = STATS[b]; c = FAM_COLOR[fam]
        a.plot([s["lo"], s["hi"]], [y, y], color=c, lw=1.6, solid_capstyle="round")
        a.scatter(s["mean"], y, s=26, color=c, edgecolor="white", lw=0.6, zorder=3)
        a.text(1.03, y, f"{s['mean']:+.2f} pp", va="center", fontsize=7, transform=TR)
        a.text(1.25, y, f"{s['positive']} of {s['n_datasets']}", va="center", fontsize=7, transform=TR)
        ticks.append(y); labels.append(name); y += 1
    y += 0.3
a.text(1.03, 0, "mean gain", fontsize=7, fontweight="bold", va="center", transform=TR); a.text(1.25, 0, "TRACE-E higher", fontsize=7, fontweight="bold", va="center", transform=TR)
a.axvline(0, color=ZERO, lw=0.7); a.axvspan(-1, 0, color=NEG, alpha=0.12, lw=0)
a.set_yticks(ticks, labels); a.set_ylim(y - 0.5, -0.8); a.set_xlim(-1, 17); a.set_xticks([0, 4, 8, 12, 16]); a.tick_params(axis="y", length=0)
a.set_xlabel("TRACE-E minus comparator, mean F1 gain\nover 34 datasets (pp), with 95% bootstrap interval")
a.spines["left"].set_visible(False)
save(fig, "fig_gain_summary")


def grid(kind):
    fig, axs = plt.subplots(len(FAMILIES), 3, figsize=(7.2, 8.5)); k = 0
    for i, (fam, cs) in enumerate(FAMILIES):
        for j in range(3):
            a = axs[i, j]
            if j >= len(cs):
                a.axis("off"); continue
            b, name = cs[j]; s = STATS[b]; rows = s["_rows"]; lab = "abcdefghijklmnopqrstu"[k]; k += 1
            a.axhspan(YL[0], 0, color=NEG, alpha=0.12, lw=0); a.axhline(0, color=ZERO, lw=0.7); a.set_ylim(*YL); a.set_yticks(YT, YTL)
            if kind == "dataset":
                ds, m, lv, pr, _, _ = per_dataset(rows)
                for p_, xx, yy in zip(pr, lv, np.clip(m, YL[0] + 0.5, YL[1] - 0.5)):
                    u = p_ == "unit"
                    a.scatter(xx, yy, s=13, marker="o" if u else "^", lw=0.3, facecolor=UNIT if u else TIME, edgecolor="white", alpha=0.9, zorder=3)
                a.set_xlim(40, 100); a.set_xticks([40, 60, 80, 100])
                if i == len(FAMILIES) - 1: a.set_xlabel("F1 of the comparator (%)", fontsize=7)
                txt = f"({lab}) {fam}\n{name}\n{s['mean']:+.2f} pp [{s['lo']:+.2f}, {s['hi']:+.2f}]; {s['positive']} of {s['n_datasets']} datasets"
            else:
                bins = np.arange(YL[0], YL[1] + 1, 2)
                for p_, c in (("time", TIME), ("unit", UNIT)):
                    v = np.array([x for _, q, _, x in rows if q == p_]); vc = np.clip(v, YL[0] + 0.01, YL[1] - 0.01)
                    a.hist(vc, bins=bins, orientation="horizontal", color=c, alpha=0.30, lw=0)
                    a.hist(vc, bins=bins, orientation="horizontal", histtype="step", color=c, lw=0.9)
                    a.axhline(v.mean(), color=c, lw=0.8, ls=(0, (2, 2)))
                (a.set_xlabel("Number of tasks", fontsize=7) if i == len(FAMILIES) - 1 else None); a.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
                t = s["tasks"]
                txt = f"({lab}) {fam}\n{name}\nnew units {t['unit']['mean']:+.2f} pp; new periods {t['time']['mean']:+.2f} pp"
            if j == 0:
                a.set_ylabel("Gain per dataset (pp)" if kind == "dataset" else "Gain per task (pp)", fontsize=7)
            a.set_title(txt, fontsize=6.3, pad=3)
    if kind == "dataset":
        leg = [Line2D([0], [0], marker="o", ls="", mfc=UNIT, mec="white", ms=5, label="dataset tested on new units"),
               Line2D([0], [0], marker="^", ls="", mfc=TIME, mec="white", ms=5, label="dataset tested on new periods"),
               matplotlib.patches.Patch(color=NEG, alpha=0.25, label="TRACE-E lower")]
    else:
        leg = [Line2D([0], [0], color=UNIT, lw=1.2, label="tasks on new units"), Line2D([0], [0], color=TIME, lw=1.2, label="tasks on new periods"),
               Line2D([0], [0], color="#555555", lw=0.8, ls=(0, (2, 2)), label="mean"), matplotlib.patches.Patch(color=NEG, alpha=0.25, label="TRACE-E lower")]
    fig.tight_layout(h_pad=0.6, w_pad=1.0, rect=(0, 0.02, 1, 1))
    fig.legend(handles=leg, loc="lower center", ncol=len(leg), frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.005)); save(fig, f"fig_gain_{kind}")


grid("dataset"); grid("task")
json.dump({b: {k: v for k, v in s.items() if k != "_rows"} for b, s in STATS.items()}, open(OUT / "fig_gain_v7_audit.json", "w"), indent=1)
for b, s in STATS.items():
    print(b, s["mean"], [s["lo"], s["hi"]], s["positive"], s["clipped_datasets"], {p: (v["mean"], v["clipped"]) for p, v in s["tasks"].items()})
