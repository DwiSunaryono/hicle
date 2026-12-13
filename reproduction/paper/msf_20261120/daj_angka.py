"""Values for the DAJ figures, parsed from the analysis outputs (no number is typed by hand). Folders: HICLE_REGEN
(default regen_macro) for teori.txt and mekanisme.txt, HICLE_EVAL (default eval_macro) for the MiniRocket contrasts,
DAJ_TABLES for the rendered LaTeX tables (main, controls, deep). A value that cannot be found stops the caller."""
import csv
import os
import re
from pathlib import Path

R = Path(__file__).resolve().parent
REG = R / os.environ.get("HICLE_REGEN", "regen_macro")
EV = R / "extension_seed_deep_20261130" / os.environ.get("HICLE_EVAL", "eval_macro")
TAB = Path(os.environ.get("DAJ_TABLES", R / "../outputs/tables"))
NUM = r"([+-]?[\d.]+)"


def _f(x):
    return float(x)


def teori():
    t = (REG / "teori.txt").read_text(); out = {"fact": {}, "inter": {}, "share": {}, "rev": {}, "aligned": {}}
    for m in re.finditer(rf"^\s+(0-4|5-9) (\w+)\s+random {NUM} \[{NUM},{NUM}\] \| blocked {NUM} \[{NUM},{NUM}\]", t, re.M):
        out["fact"][(m.group(1), m.group(2))] = {"random": tuple(map(_f, m.group(3, 4, 5))), "blocked": tuple(map(_f, m.group(6, 7, 8)))}
    for m in re.finditer(rf"^\s+(0-4|5-9) (I|regret|aggregation)\s+{NUM} \[{NUM}, {NUM}\] pos (\d+)/(\d+)", t, re.M):
        out["inter"][(m.group(1), m.group(2))] = (*map(_f, m.group(3, 4, 5)), int(m.group(6)), int(m.group(7)))
    for m in re.finditer(r"(0-4|5-9) share of I from the regret term: ([\d.]+); Wilcoxon regret term p=([\d.e-]+), aggregation term p=([\d.e-]+)", t):
        out["share"][m.group(1)] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
    for m in re.finditer(r"(0-4|5-9) (random|blocked): single pick changes (\d+)/(\d+), reversal (\d+)/(\d+) \(([\d.]+)\)", t):
        out["rev"][(m.group(1), m.group(2))] = (int(m.group(5)), int(m.group(6)), float(m.group(7)))
    for sec in re.finditer(r"^## aligned \| short->four \| (all|unit|time): tasks (\d+), datasets (\d+)\n((?:   .*\n)+)", t, re.M):
        d = {"n": int(sec.group(3))}
        for m in re.finditer(rf"^\s+(\w+)\s+{NUM} \[{NUM}, {NUM}\] pos (\d+)/(\d+)", sec.group(4), re.M):
            d[m.group(1)] = tuple(map(_f, m.group(2, 3, 4)))
        out["aligned"][sec.group(1)] = d
    return out


def mekanisme():
    t = (REG / "mekanisme.txt").read_text(); out = {}
    for k in ("rho_random", "rho_blocked", "regret_single_random", "regret_single", "regret_comm_random", "regret_comm", "oof_optimism_random", "oof_optimism_blocked"):
        m = re.search(rf"^{k}\s+{NUM} \[{NUM}, {NUM}\]", t, re.M); out[k] = tuple(map(_f, m.group(1, 2, 3)))
    return out


def table_rows(name):
    return [ln for ln in (TAB / f"{name}.tex").read_text().splitlines() if "&" in ln and "\\\\" in ln]


def pval(cell):
    cell = cell.strip().strip("$")
    return "<10$^{-4}$" if "10^{-4}" in cell else cell


def forest():
    rows = []
    main = {ln.split("&")[0].strip(): [c.strip() for c in ln.rstrip("\\ ").split("&")] for ln in table_rows("tab_main")}
    rows.append(("Tabular and AutoML pipelines (Holm, 4 comparisons)", None))
    for lab in ("AutoGluon + TabPFN-3", "AutoGluon without TabPFN-3", "AutoGluon, grouped bagging", "Multi-scale TabPFN fusion"):
        c = main[lab]; lo, hi = map(_f, re.findall(NUM, c[3])); rows.append((lab, (_f(c[2].strip("$")), lo, hi, f"{c[5]}/{c[1]}", pval(c[6]))))
    ctrl = {ln.split("&")[0].strip(): [c.strip() for c in ln.rstrip("\\ ").split("&")] for ln in table_rows("tab_controls")}
    rows.append(("Design controls (Holm, 4 comparisons)", None))
    for key, lab in (("Selected single pair from HiCLE pool", "Selected single pair"), ("S1: top five within the selected scale", "Top five within the selected scale"),
                     ("S2: best five within one scale", "Best five within one scale"), ("Fixed joint scale with HGB", "Fixed joint scale with HGB")):
        c = ctrl[key]; lo, hi = map(_f, re.findall(NUM, c[2])); rows.append((lab, (_f(c[1].strip("$")), lo, hi, c[3], pval(c[4]))))
    deep = {ln.split("&")[0].strip(): ln for ln in table_rows("tab_deep")}
    rows.append(("Sequential networks, 20 rows + short summaries", None))
    for net in ("LSTM", "GRU", "BiLSTM", "BiGRU", "Transformer"):
        cell = deep[net].split("&")[3]; m, lo, hi, pos = re.search(rf"\${NUM}\$ \[{NUM}, {NUM}\], (\d+)", cell).groups(); rows.append((net, (_f(m), _f(lo), _f(hi), f"{pos}/34", "")))
    cell = next(ln for k, ln in deep.items() if "among all 30" in k).split("&")[1]
    m, lo, hi, pos = re.search(rf"\${NUM}\$ \[{NUM}, {NUM}\], (\d+)", cell).groups(); rows.append(("Best of 30 configurations by OOF F1", (_f(m), _f(lo), _f(hi), f"{pos}/34", "")))
    rc = {r["comparator"]: r for r in csv.DictReader(open(EV / "rocket_contrasts.csv")) if r["subset"] == "all"}
    assert all(r["n_seeds"] == "3" and r["missing_tasks"] == "0" for r in rc.values()), "MiniRocket contrasts incomplete"
    rows.append(("Convolution-kernel baseline, MiniRocket (Holm, 3 comparisons)", None))
    for lab, key in (("20 raw rows", "minirocket|raw_short"), ("20 rows + short summaries", "minirocket|hybrid"), ("Selected by OOF F1", "minirocket_selected")):
        r = rc[key]; p = float(r["p_holm"]); rows.append((lab, (_f(r["mean"]), _f(r["lo"]), _f(r["hi"]), f"{r['positive']}/{r['n_datasets']}", "<10$^{-4}$" if p < 1e-4 else f"{p:.3f}")))
    fmt = lambda p: "<10$^{-4}$" if p < 1e-4 else f"{p:.3f}"  # noqa: E731
    if (EV / "kernel_contrasts.csv").exists():
        kc = {r["comparator"]: r for r in csv.DictReader(open(EV / "kernel_contrasts.csv")) if r["subset"] == "all"}
        assert len(kc) == 10 and all(r["n_seeds"] == "1" and r["missing_tasks"] == "0" for r in kc.values()), "kernel contrasts incomplete"
        rows.append(("Convolution-kernel baselines, seed 20118 (Holm, 10 comparisons)", None))
        for lab, key in (("MultiRocket, selected by OOF F1", "multirocket_selected"), ("Hydra, selected by OOF F1", "hydra_selected"),
                         ("Hydra-MultiRocket, selected by OOF F1", "hydramr_selected"), ("Best of 12 kernel configurations", "kernel_selected")):
            r = kc[key]; rows.append((lab, (_f(r["mean"]), _f(r["lo"]), _f(r["hi"]), f"{r['positive']}/{r['n_datasets']}", fmt(float(r["p_holm"])))))
    if (EV / "hc2_contrasts.csv").exists():
        r = next(r for r in csv.DictReader(open(EV / "hc2_contrasts.csv")) if r["subset"] == "all")
        rows.append((f"Contracted HIVE-COTE 2.0, seed 20118 ({r['n_datasets']} datasets)", None))
        rows.append(("Single contracted configuration", (_f(r["mean"]), _f(r["lo"]), _f(r["hi"]), f"{r['positive']}/{r['n_datasets']}", fmt(float(r["p_wilcoxon"])))))
    return rows
