"""LaTeX table bodies (booktabs) of the article from the corrected results (fold correction and fold-local statistics), no fit.
Sources: regen_lokal/{per_task,contrasts,rinci_per_task,mekanisme_per_task}.csv, regen_lokal/{macro,sensitivitas_dan_perubahan}.txt
values recomputed here, extension_seed_deep_20261130/eval_lokal/*.csv. Aggregation: task -> dataset mean -> mean over
datasets; bootstrap over datasets (5000 draws, a fresh generator with seed 20261120 per contrast); Wilcoxon two-sided;
Holm within the pre-specified test families. tab_datasets.tex keeps the earlier template rows and replaces the two
gain columns; rows are matched to panel identifiers through the archived gains (regen_asli), and a mismatch stops the
script. Output <TABEL_OUT>/*.tex and <TABEL_OUT>/tabel_utama_audit.json.
Usage: python tabel_utama.py"""
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import os
R = Path(__file__).resolve().parent; RL = R / os.environ.get("HICLE_REGEN", "regen_lokal"); EV = R / "extension_seed_deep_20261130" / os.environ.get("HICLE_EVAL", "eval_lokal")
OUT = Path(os.environ.get("TABEL_OUT", R / ".." / "outputs" / "tables_step")); OUT.mkdir(parents=True, exist_ok=True)
MACRO = os.environ.get("HICLE_METRIK") == "macro"  # primary metric macro-F1: the sensitivity rows report the archived mixed F1, balanced accuracy and G-mean
OLD = R / "templates/tables"
AUDIT = {}


def boot(x):
    rng = np.random.default_rng(20261120); b = [rng.choice(x, len(x)).mean() for _ in range(5000)]
    return float(np.quantile(b, .025)), float(np.quantile(b, .975))


def summ(per_task, ds):
    """per_task: Series of task-level values; ds: Series of dataset ids, same index."""
    x = per_task.groupby(ds, sort=False).mean().dropna().values; lo, hi = boot(x)  # dataset order of first appearance, as regen_lokal.py
    p = float(wilcoxon(x).pvalue) if len(x) > 1 and np.any(x != 0) else 1.0
    return dict(n=len(x), mean=float(x.mean()), median=float(np.median(x)), pos=int((x > 0).sum()), lo=lo, hi=hi, p=p)


def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for i, k in enumerate(o):
        run = max(run, (len(ps) - i) * ps[k]); adj[k] = min(1, run)
    return adj


def g(v):
    return f"${v:+.2f}$"


def ci(s):
    return f"$[{s['lo']:+.2f}, {s['hi']:+.2f}]$" if s["n"] >= 3 else "--"


def pv(p):
    return "$<10^{-4}$" if p < 1e-4 else f"${p:.4f}$" if p < 0.001 else f"${p:.3f}$"


def write(name, lines):
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    pt = pd.read_csv(RL / "per_task.csv", dtype={"round": str}); H = pt[pt["round"].isin(["29", "f4"]) & (pt.dataset != "dsadc")]
    ri = pd.read_csv(RL / "rinci_per_task.csv", dtype={"round": str}); HR = ri[ri["round"].isin(["29", "f4"]) & (ri.dataset != "dsadc")]
    sub = {"all": lambda d: d, "unit": lambda d: d[d.protocol == "unit"], "time": lambda d: d[d.protocol == "time"]}

    # ---- main comparison (comparator family, Holm over 4) ----
    comps = [("ag_tpf", "AutoGluon + TabPFN-3"), ("ag_short", "AutoGluon without TabPFN-3"), ("ag_grp", "AutoGluon, grouped bagging"), ("v2_tpf", "Multi-scale TabPFN fusion")]
    S = {b: summ(H.main - H[b], H.dataset) for b, _ in comps}; adj = holm(np.array([S[b]["p"] for b, _ in comps]))
    L = [r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule", r"\textbf{Comparator} & $n$ & $\bar{\Delta}$ & \textbf{95\% CI} & \textbf{Med.} & \textbf{Pos.} & $p_{\mathrm{Holm}}$ \\", r"\midrule"]
    for (b, name), a in zip(comps, adj):
        s = S[b]; L.append(f"{name} & {s['n']} & {g(s['mean'])} & {ci(s)} & {g(s['median'])} & {s['pos']} & {pv(a)} \\\\")
        if b == "ag_tpf":
            for p in ("unit", "time"):
                d = sub[p](H); t = summ(d.main - d[b], d.dataset)
                L.append(f"\\quad {'new units' if p == 'unit' else 'later periods'} & {t['n']} & {g(t['mean'])} & {ci(t)} & {g(t['median'])} & {t['pos']} & -- \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]; write("tab_main", L); AUDIT["main"] = {b: S[b] | {"p_holm": float(a)} for (b, _), a in zip(comps, adj)}

    # ---- controls (Holm over 4) ----
    ctr = [("selected", "Selected single pair (Seglearn-style)"), ("S1", "S1: top five within the selected scale"), ("S2", "S2: best five within one scale"), ("fixed", "Fixed joint scale with HGB")]
    S = {b: summ(H.main - H[b], H.dataset) for b, _ in ctr}; adj = holm(np.array([S[b]["p"] for b, _ in ctr]))
    L = [r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule", r"\textbf{HiCLE minus} & $\bar{\Delta}$ & \textbf{95\% CI} & \textbf{Pos.} & $p_{\mathrm{Holm}}$ & \textbf{New units} & \textbf{Later periods} \\", r"\midrule"]
    for (b, name), a in zip(ctr, adj):
        s = S[b]; u = summ(sub["unit"](H).main - sub["unit"](H)[b], sub["unit"](H).dataset); t = summ(sub["time"](H).main - sub["time"](H)[b], sub["time"](H).dataset)
        L.append(f"{name} & {g(s['mean'])} & {ci(s)} & {s['pos']}/{s['n']} & {pv(a)} & {g(u['mean'])} ({u['pos']}/{u['n']}) & {g(t['mean'])} ({t['pos']}/{t['n']}) \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]; write("tab_controls", L); AUDIT["controls"] = {b: S[b] | {"p_holm": float(a)} for (b, _), a in zip(ctr, adj)}

    # ---- decomposition C47 ----
    L = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule", r"\textbf{Subset} & \textbf{Short pool minus AutoGluon} & \textbf{Four scales minus short pool} & \textbf{Total} \\", r"\midrule"]
    AUDIT["decomposition"] = {}
    for p, lab in (("all", "All datasets"), ("unit", "New units"), ("time", "Later periods")):
        d = sub[p](HR); a = summ(d["pool:short"] - d.ag_tpf, d.dataset); b = summ(d["pool:four scales"] - d["pool:short"], d.dataset)
        L.append(f"{lab} ($n={a['n']}$) & {g(a['mean'])} {ci(a)}, {a['pos']}/{a['n']} & {g(b['mean'])} {ci(b)}, {b['pos']}/{b['n']} & {g(a['mean'] + b['mean'])} \\\\")
        AUDIT["decomposition"][p] = dict(short_minus_ag=a, four_minus_short=b)
    L += [r"\bottomrule", r"\end{tabular}"]; write("tab_decomposition", L)

    # ---- scale-pool ablation ----
    pools = [("short", "Short context only"), ("shortu", "Unit-normalized scale only"), ("joint", "Joint scale only"), ("long", "Long scale only"), ("short+long+joint", "Short, long, and joint"), ("four scales", "Four scales (HiCLE)")]
    L = [r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule", r"& \multicolumn{3}{c}{\textbf{Splits 0--4 with fresh set}} & \multicolumn{3}{c}{\textbf{Splits 5--9}} \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"\textbf{Candidate pool} & All & New units & Later periods & All & New units & Later periods \\", r"\midrule"]
    AUDIT["ablation"] = {}
    for k, name in pools:
        cells = []
        for rk in ("29", "s59"):
            for p in ("all", "unit", "time"):
                d = sub[p](ri[ri["round"] == rk]); v = (d[f"pool:{k}"] - d.ag_tpf).groupby(d.dataset).mean().mean(); cells.append(g(v)); AUDIT["ablation"][f"{k}|{rk}|{p}"] = float(v)
        L.append(f"{name} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]; write("tab_ablation", L)

    # ---- interaction ----
    L = [r"\begin{tabular}{@{}p{7.1cm}cc@{}}", r"\toprule", r"\textbf{Contrast on new units} & \textbf{Splits 0--4} & \textbf{Splits 5--9} \\", r"\midrule"]
    rows = {}
    for lab, keep in (("0-4", lambda d: d["round"].isin(["29", "f4"]) & (d.dataset != "dsadc")), ("5-9", lambda d: d["round"] == "s59")):
        d = pt[keep(pt) & pt.A.notna()]; m = ri[keep(ri) & ri.nlong_random.notna()]
        rows[lab] = dict(inter=summ((d.D - d.B) - (d.C - d.A), d.dataset), fold_short=summ(d.B - d.A, d.dataset)["mean"], fold_four=summ(d.D - d.C, d.dataset)["mean"],
                         scale_rand=summ(d.C - d.A, d.dataset)["mean"], scale_block=summ(d.D - d.B, d.dataset)["mean"],
                         nl_block=m.groupby("dataset").nlong_blocked.mean().mean(), nl_rand=m.groupby("dataset").nlong_random.mean().mean())
    a, b = rows["0-4"], rows["5-9"]
    L.append(f"Interaction, extra scales under unit-withholding minus under random-row folds & {g(a['inter']['mean'])} ({a['inter']['pos']}/{a['inter']['n']}) {ci(a['inter'])} & {g(b['inter']['mean'])} ({b['inter']['pos']}/{b['inter']['n']}) {ci(b['inter'])} \\\\")
    for key, lab in (("scale_rand", "Effect of extra scales, random-row folds"), ("scale_block", "Effect of extra scales, unit-withholding folds"), ("fold_short", "Effect of unit-withholding folds, short context only"), ("fold_four", "Effect of unit-withholding folds, four scales")):
        L.append(f"{lab} & {g(a[key])} & {g(b[key])} \\\\")
    L += [r"\midrule", f"Long-context members among five, unit-withholding & {a['nl_block']:.2f} & {b['nl_block']:.2f} \\\\", f"Long-context members among five, random-row & {a['nl_rand']:.2f} & {b['nl_rand']:.2f} \\\\", r"\bottomrule", r"\end{tabular}"]
    write("tab_interaction", L); AUDIT["interaction"] = rows

    # ---- selection diagnostics (new units with both OOF sets) ----
    mk = pd.read_csv(RL / "mekanisme_per_task.csv"); u = mk.dropna(subset=["rho_random"])
    L = [r"\begin{tabular}{@{}lcc@{}}", r"\toprule", r"\textbf{Diagnostic (new units, " + f"{u.dataset.nunique()} datasets" + r")} & \textbf{Random-row folds} & \textbf{Unit-withholding folds} \\", r"\midrule"]
    AUDIT["selection"] = {}
    for a, b, lab, fmt in (("rho_random", "rho_blocked", "Rank agreement of OOF and TEST F1 (Spearman)", "{:+.2f}"), ("oof_optimism_random", "oof_optimism_blocked", "Validation optimism of the five selected (pp)", "{:+.2f}"),
                           ("regret_single_random", "regret_single", "Selection regret, single selected candidate (pp)", "{:.2f}"), ("regret_comm_random", "regret_comm", "Selection regret, committee (pp)", "{:.2f}")):
        x, y = u.groupby("dataset")[a].mean(), u.groupby("dataset")[b].mean(); sx, sy = summ(u[a], u.dataset), summ(u[b], u.dataset)
        L.append(f"{lab} & ${fmt.format(sx['mean'])}$ {ci(sx)} & ${fmt.format(sy['mean'])}$ {ci(sy)} \\\\"); AUDIT["selection"][lab] = dict(random=sx, blocked=sy)
    d = (u.groupby("dataset").rho_blocked.mean() - u.groupby("dataset").rho_random.mean()); o = (u.groupby("dataset").oof_optimism_random.mean() - u.groupby("dataset").oof_optimism_blocked.mean())
    L += [r"\midrule", f"Datasets with higher agreement under unit-withholding folds & \\multicolumn{{2}}{{c}}{{{int((d > 0).sum())} of {len(d)}}} \\\\",
          f"Datasets with lower optimism under unit-withholding folds & \\multicolumn{{2}}{{c}}{{{int((o > 0).sum())} of {len(o)}}} \\\\", r"\bottomrule", r"\end{tabular}"]
    write("tab_selection", L)

    # ---- deep (Holm families 7 and 10, as eval_lokal) ----
    dc = pd.concat([pd.read_csv(EV / "deep_contrasts.csv"), pd.read_csv(EV / "deep_rnn_contrasts.csv")]); dc = dc[dc.subset == "all"].drop_duplicates("comparator")
    arch = [("lstm", "LSTM"), ("gru", "GRU"), ("bilstm", "BiLSTM"), ("bigru", "BiGRU"), ("transformer", "Transformer")]
    L = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule", r"\textbf{Network} & \textbf{20 previous rows} & \textbf{160 previous rows} & \textbf{20 rows + short-context summaries} \\", r"\midrule"]
    cell = lambda k: (lambda r: f"{g(r.iloc[0]['mean'])} [{r.iloc[0]['lo']:+.2f}, {r.iloc[0]['hi']:+.2f}], {int(r.iloc[0]['positive'])}")(dc[dc.comparator == k])
    for k, name in arch:
        L.append(f"{name} & {cell(k + '|raw_short')} & {cell(k + '|raw_long')} & {cell(k + '|hybrid')} \\\\")
    L += [r"\midrule", r"\multicolumn{4}{@{}l}{\textit{Configuration selected by OOF F1}} \\"]
    for k, name in (("dl_selected", "among 12 GRU and Transformer"), ("rnn_selected", "among 18 LSTM, BiGRU, and BiLSTM"), ("all30_selected", "among all 30")):
        L.append(f"\\quad {name} & \\multicolumn{{3}}{{c}}{{{cell(k)}}} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]; write("tab_deep", L); AUDIT["deep"] = dc[["comparator", "mean", "lo", "hi", "positive", "p_holm"]].to_dict("records")

    # ---- fusion ----
    unver = {"cicids_o0", "cicids_o1", "cicids_o2", "cicids_o3", "cicids_o4", "ghcnmyc_o0", "ghcnmyc_o3", "harc_o1", "harc_o4", "physiolos_o2", "retailc_o0", "retailc_o3", "stdbc_o2"}
    F = H[H.v2_tpf.notna()]; C = pt[(pt["round"] == "f4") & (pt.dataset != "dsadc") & pt.v2_tpf.notna()]
    L = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule", r"\textbf{Subset} & $n$ & $\bar{\Delta}$ (pp) & \textbf{95\% CI} & \textbf{Median} & \textbf{Positive} \\", r"\midrule"]
    AUDIT["fusion"] = {}
    for lab, d in (("Pooled 34 datasets, all", F), (r"\quad new units", sub["unit"](F)), (r"\quad later periods", sub["time"](F)), ("Confirmation, new units", sub["unit"](C)), ("Confirmation, later periods", sub["time"](C)),
                   ("Pooled, without 13 tasks lacking a version record", F[~((F["round"] == "29") & F.task.isin(unver))])):
        s = summ(d.main - d.v2_tpf, d.dataset); L.append(f"{lab} & {s['n']} & {g(s['mean'])} & {ci(s)} & {g(s['median'])} & {s['pos']} \\\\"); AUDIT["fusion"][lab] = s
    L += [r"\bottomrule", r"\end{tabular}"]; write("tab_fusion", L)

    # ---- rounds ----
    L = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule", r"\textbf{Round} & $n$ & $\bar{\Delta}$ & \textbf{95\% CI} & \textbf{Pos.} \\", r"\midrule"]
    AUDIT["rounds"] = {}
    for lab, d in (("0--4 with fresh set", pt[pt["round"] == "29"]), ("5--9", pt[pt["round"] == "s59"]), ("Confirmation", pt[pt["round"] == "f4"]), ("Confirmation without excluded", pt[(pt["round"] == "f4") & (pt.dataset != "dsadc")]),
                   ("Pooled 34", H), ("Pooled 35, with excluded", pt[pt["round"].isin(["29", "f4"])])):
        for p in ("all", "unit", "time"):
            dd = sub[p](d)
            if dd.dataset.nunique() < 2:
                continue
            s = summ(dd.main - dd.ag_tpf, dd.dataset); L.append(f"{lab if p == 'all' else chr(92) + 'quad ' + ('units' if p == 'unit' else 'periods')} & {s['n']} & {g(s['mean'])} & {ci(s)} & {s['pos']} \\\\"); AUDIT["rounds"][f"{lab}|{p}"] = s
    L += [r"\bottomrule", r"\end{tabular}"]; write("tab_rounds", L)

    # ---- robustness ----
    sc = pd.read_csv(EV / "seed_contrasts.csv"); seed = sc[(sc.subset == "all") & sc.contrast.str.contains("seed mean")].iloc[0]
    per_seed = sc[(sc.subset == "all") & sc.contrast.str.match(r"TRACE-E seed \d")]
    macro = ((RL / "macro.txt").read_text().splitlines()[0] if not MACRO else "n=0 +0 [+0, +0] pos 0/0"); mm = re.search(r"n=(\d+) ([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\] pos (\d+)/(\d+)", macro)
    mt = pd.read_csv(R / "audit/missing_class_time.csv"); bad = set(mt[(mt.val_blocks_missing > 0) | (mt.fit_missing.astype(str) != "{}")].task) | {f"pamap2c_o{i}" for i in (0, 1, 2, 3, 8, 9)}
    cl = H[~H.task.isin(bad)]; s_cl = summ(cl.main - cl.ag_tpf, cl.dataset); s35 = AUDIT["rounds"]["Pooled 35, with excluded|all"]
    L = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule", r"\textbf{Check (gain over AutoGluon + TabPFN-3)} & $\bar{\Delta}$ & \textbf{95\% CI} & \textbf{Pos.} \\", r"\midrule",
         f"Learner seeds 20118, 31337, 42421 (mean over seeds) & {g(seed['mean'])} & $[{seed['lo']:+.2f}, {seed['hi']:+.2f}]$ & {int(seed['positive'])}/{int(seed['n_datasets'])} \\\\",
         f"\\quad per seed & \\multicolumn{{3}}{{c}}{{{', '.join(f'{v:+.2f}' for v in per_seed['mean'])}}} \\\\",
         f"Without task-splits whose validation folds miss a class & {g(s_cl['mean'])} & {ci(s_cl)} & {s_cl['pos']}/{s_cl['n']} \\\\",
         *([f"Macro-F1 on every task & {g(float(mm.group(2)))} & $[{float(mm.group(3)):+.2f}, {float(mm.group(4)):+.2f}]$ & {mm.group(5)}/{mm.group(6)} \\\\"] if not MACRO else
           [f"{lab} & {g(float(m_.group(1)))} & $[{float(m_.group(2)):+.2f}, {float(m_.group(3)):+.2f}]$ & {m_.group(4)}/{m_.group(5)} \\\\" for lab, key in (("Mixed F1 (archived rule)", "mixedF1"), ("Balanced accuracy", "BA"), ("G-mean", "Gmean"))
            for m_ in [re.search(rf"^{key}\s+([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\] pos (\d+)/(\d+)", (RL / "metrik.txt").read_text(), re.M)]]),
         f"With the excluded dataset (35 datasets) & {g(s35['mean'])} & {ci(s35)} & {s35['pos']}/{s35['n']} \\\\", r"\bottomrule", r"\end{tabular}"]
    write("tab_robust", L); AUDIT["robust"] = dict(seed=seed.to_dict(), without_faulty=s_cl, n_faulty_excluded_tasks=int(H.task.isin(bad).sum()), macro=macro)

    # ---- tuning ----
    T = pd.read_csv(EV / "tuned_per_task.csv"); SP = pd.read_csv(EV / "seed_per_task.csv"); SP = SP[SP.seed_base == 20118].set_index("task"); T = T.set_index("task")
    dd = T.f1 - SP.loc[T.index, "f1"]; dsx = T.dataset
    L = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule", r"\textbf{Contrast (34 tasks, split 0, seed 20118)} & $\bar{\Delta}$ & \textbf{95\% CI} & \textbf{Up / down} & $p$ \\", r"\midrule"]
    AUDIT["tuning"] = {}
    for lab, m in (("Tuned minus fixed, all", slice(None)), (r"\quad new units", T.protocol == "unit"), (r"\quad later periods", T.protocol == "time")):
        x = dd[m]; s = summ(x, dsx[m]); L.append(f"{lab} & {g(s['mean'])} & {ci(s)} & {int((x > 1e-9).sum())} / {int((x < -1e-9).sum())} & {pv(s['p'])} \\\\"); AUDIT["tuning"][lab] = s
    for lab, f in (("Tuned minus AutoGluon + TabPFN-3", T.f1 - T.comparator_f1), ("Fixed minus AutoGluon + TabPFN-3", SP.loc[T.index, "f1"] - SP.loc[T.index, "comparator_f1"])):
        s = summ(f, dsx); L.append(f"{lab} & {g(s['mean'])} & {ci(s)} & {s['pos']} / {s['n'] - s['pos']} & {pv(s['p'])} \\\\"); AUDIT["tuning"][lab] = s
    L += [r"\bottomrule", r"\end{tabular}"]; write("tab_tuning", L)

    # ---- dataset table: replace the two gain columns ----
    old = pd.read_csv(R / "regen_asli/per_task.csv", dtype={"round": str}); OH = old[old["round"].isin(["29", "f4"]) & (old.dataset != "dsadc")]
    og_ag = (OH.main - OH.ag_tpf).groupby(OH.dataset).mean().round(2); og_fu = (OH.main - OH.v2_tpf).groupby(OH.dataset).mean().round(2)
    ng_ag = (H.main - H.ag_tpf).groupby(H.dataset).mean(); ng_fu = (H.main - H.v2_tpf).groupby(H.dataset).mean()
    out, used = [], set()
    for line in (OLD / "tab_datasets.tex").read_text().splitlines():
        m = re.search(r"& \$([+-][\d.]+)\$ & (\$([+-][\d.]+)\$|--) \\\\\s*$", line)
        if m and "&" in line:
            a = float(m.group(1)); fu = None if m.group(2) == "--" else float(m.group(3))
            cand = [d for d in og_ag.index if abs(og_ag[d] - a) < 0.006 and (fu is None or (d in og_fu.index and abs(og_fu[d] - fu) < 0.006)) and d not in used]
            assert len(cand) == 1, (line, cand); d = cand[0]; used.add(d)
            new_fu = "--" if fu is None else f"${ng_fu[d]:+.2f}$"
            line = line[:m.start()] + f"& ${ng_ag[d]:+.2f}$ & {new_fu} \\\\"
        out.append(line.replace(" & F4 & ", " & Conf. & "))  # confirmation round, named as in the text
    assert len(used) == 34, len(used)
    (OUT / "tab_datasets.tex").write_text("\n".join(out) + "\n")
    for f in ("tab_eda_stats.tex", "tab_rules.tex"):  # unchanged by the correction (descriptive / development data)
        (OUT / f).write_text((OLD / f).read_text())
    json.dump(AUDIT, open(OUT / "tabel_utama_audit.json", "w"), indent=1, default=float)
    print("written:", sorted(p.name for p in OUT.glob("*.tex")))
