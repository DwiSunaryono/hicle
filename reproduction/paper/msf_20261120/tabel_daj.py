"""DAJ-specific tables built from the analysis outputs (no number typed by hand):
  tab_ablation.tex         the pool-ablation table of tabel_utama.py with a lower block: 95% intervals of the short-only and
                           long-only pools and of long minus short, per round and deployment scenario (<regen>/ablasi_ci.txt)
  tab_robust_summary.tex   robustness summary of the corrected evaluation under the primary metric, with the archived
                           mixed-F1 value of each check where one exists (regen_lokal, eval_lokal)
  tab_kernel.tex           convolution-kernel baselines (MultiRocket, Hydra, Hydra-MultiRocket, seed 20118) and contracted
                           HIVE-COTE 2.0: HiCLE minus baseline, all tasks with Holm, new units and later periods descriptive
                           (<eval>/kernel_contrasts.csv, hc2_contrasts.csv)
Inputs: HICLE_REGEN (primary, default regen_macro), HICLE_EVAL (default eval_macro), TABEL_OUT (tables of tabel_utama.py).
Usage: python tabel_daj.py"""
import os
import re
from pathlib import Path

R = Path(__file__).resolve().parent
REG = R / os.environ.get("HICLE_REGEN", "regen_macro"); EV = R / "extension_seed_deep_20261130" / os.environ.get("HICLE_EVAL", "eval_macro")
OLD, OEV = R / "regen_lokal", R / "extension_seed_deep_20261130" / "eval_lokal"
OUT = Path(os.environ.get("TABEL_OUT", R / "../outputs/tables_step")); N = r"([+-]?[\d.]+)"


def grab(path, pattern):
    m = re.search(pattern, Path(path).read_text(), re.M)
    assert m, (path, pattern); return m


def g(x):
    return f"${float(x):+.2f}$"


def est(m, i=0):
    return f"${float(m.group(i + 1)):+.2f}$ $[{float(m.group(i + 2)):+.2f}, {float(m.group(i + 3)):+.2f}]$"


# ---- Table 12 lower block ----
ci = {}
for ln in (REG / "ablasi_ci.txt").read_text().splitlines():
    m = re.match(rf"(0-4|5-9) (unit|time)\s+(long - AG|short - AG|long - short)\s+n=\s*(\d+) {N} \[{N}, {N}\]", ln)
    if m:
        ci[(m.group(1), m.group(2), m.group(3))] = (float(m.group(5)), float(m.group(6)), float(m.group(7)), int(m.group(4)))
cols = [("0-4", "unit"), ("0-4", "time"), ("5-9", "unit"), ("5-9", "time")]


def iv(k):
    return f"$[{k[1]:+.2f}, {k[2]:+.2f}]$"


def lms(k):
    clear = k[1] > 0 or k[2] < 0
    v = f"$\\mathbf{{{k[0]:+.2f}}}$" if clear else f"${k[0]:+.2f}$"
    return f"{v} $[{k[1]:+.2f}, {k[2]:+.2f}]$"


block = [r"\midrule", r"\multicolumn{7}{@{}l}{\textit{Long-only against short-only pool, mean with 95\% interval over datasets}} \\",
         "Short context only & -- & " + " & ".join(iv(ci[(a, b, "short - AG")]) for a, b in cols[:2]) + " & -- & " + " & ".join(iv(ci[(a, b, "short - AG")]) for a, b in cols[2:]) + r" \\",
         "Long scale only & -- & " + " & ".join(iv(ci[(a, b, "long - AG")]) for a, b in cols[:2]) + " & -- & " + " & ".join(iv(ci[(a, b, "long - AG")]) for a, b in cols[2:]) + r" \\",
         r"\textbf{Long minus short} & -- & " + " & ".join(lms(ci[(a, b, "long - short")]) for a, b in cols[:2]) + " & -- & " + " & ".join(lms(ci[(a, b, "long - short")]) for a, b in cols[2:]) + r" \\",
         "Datasets & " + str(ci[cols[0] + ("long - AG",)][3] + ci[cols[1] + ("long - AG",)][3]) + " & " + " & ".join(str(ci[(a, b, "long - AG")][3]) for a, b in cols[:2])
         + " & " + str(ci[cols[2] + ("long - AG",)][3] + ci[cols[3] + ("long - AG",)][3]) + " & " + " & ".join(str(ci[(a, b, "long - AG")][3]) for a, b in cols[2:]) + r" \\"]
t = (OUT / "tab_ablation.tex").read_text()
if block[1] in t:  # the lower block from an earlier run is removed first, so that repeated runs give the same table
    t = t[:t.index(r"\midrule" + "\n" + block[1])] + t[t.index(r"\bottomrule"):]
    t = t.replace(r"\textbf{Short context only} &", "Short context only &", 1).replace(r"\textbf{Long scale only} &", "Long scale only &", 1)
t = t.replace("Short context only &", r"\textbf{Short context only} &", 1).replace("Long scale only &", r"\textbf{Long scale only} &", 1)
t = t.replace(r"\bottomrule", "\n".join(block) + "\n" + r"\bottomrule", 1)
(OUT / "tab_ablation.tex").write_text(t)

# ---- robustness summary ----
PAT = rf"n=\s*(\d+) {N} \[{N}, {N}\] med {N} pos (\d+)/(\d+)"


def rinci(path, label):
    return grab(path, rf"^{re.escape(label)}\s+all\s+{PAT}")


def row(label, role, m_new, pos_new, m_old, reading):
    return f"{label} & {role} & {m_new} & {pos_new} & {m_old} & {reading} \\\\"


main_n = rinci(REG / "rinci.txt", "pooled 34"); main_o = rinci(OLD / "rinci.txt", "pooled 34")
i04 = grab(REG / "teori.txt", rf"^\s+0-4 I\s+{N} \[{N}, {N}\] pos (\d+)/(\d+)"); i04o = grab(OLD / "teori.txt", rf"^\s+0-4 I\s+{N} \[{N}, {N}\] pos (\d+)/(\d+)")
i59 = grab(REG / "teori.txt", rf"^\s+5-9 I\s+{N} \[{N}, {N}\] pos (\d+)/(\d+)"); i59o = grab(OLD / "teori.txt", rf"^\s+5-9 I\s+{N} \[{N}, {N}\] pos (\d+)/(\d+)")
r59 = rinci(REG / "rinci.txt", "5-9"); r59o = rinci(OLD / "rinci.txt", "5-9")
cl = grab(REG / "sensitivitas_kelas.txt", rf"without faulty\s+n=(\d+) {N} \[{N}, {N}\] pos (\d+)/(\d+)")
clo = grab(OLD / "sensitivitas_kelas.txt" if (OLD / "sensitivitas_kelas.txt").exists() else REG / "sensitivitas_kelas.txt", rf"without faulty\s+n=(\d+) {N} \[{N}, {N}\] pos (\d+)/(\d+)")
mt = {k: grab(REG / "metrik.txt", rf"^{k}\s+{N} \[{N}, {N}\] pos (\d+)/(\d+)") for k in ("BA", "Gmean")}
sd = grab(EV / "seed_contrasts.csv", rf"^TRACE-E seed mean[^,]*,all,(\d+),\d+,{N},{N},(\d+),{N},{N}"); sdo = grab(OEV / "seed_contrasts.csv", rf"^TRACE-E seed mean[^,]*,all,(\d+),\d+,{N},{N},(\d+),{N},{N}")
tu = grab(OUT / "tab_tuning.tex", rf"^Tuned minus fixed, all & \${N}\$ & \$\[{N}, {N}\]\$ & (\d+) / (\d+) & \$([\d.]+)\$")
tuo = grab(R / "templates/tables/tab_tuning.tex", rf"^Tuned minus fixed, all & \${N}\$ & \$\[{N}, {N}\]\$ & (\d+) / (\d+) & \$([\d.]+)\$")
ex = rinci(REG / "rinci.txt", "pooled 35 (with excluded)"); exo = rinci(OLD / "rinci.txt", "pooled 35 (with excluded)")
L = [r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{5.6cm}ccccc>{\raggedright\arraybackslash}p{3.6cm}@{}}", r"\toprule",
     r"\textbf{Check} & \textbf{Role} & \textbf{Macro-F1} $\bar{\Delta}$ \textbf{[95\% CI]} & \textbf{Higher} & \textbf{Mixed F1 (archived)} & \textbf{Reading} \\", r"\midrule",
     row("Main gain, corrected evaluation (fold-local feature statistics, class-complete unit folds)", "P", est(main_n, 1), f"{main_n.group(6)}/{main_n.group(7)}", g(main_o.group(2)), "primary comparison"),
     row("Validation--expansion interaction, splits 0--4, new units", "P", est(i04), f"{i04.group(4)}/{i04.group(5)}", g(i04o.group(1)), "first-round factorial"),
     row("Validation--expansion interaction, splits 5--9, new units", "R", est(i59), f"{i59.group(4)}/{i59.group(5)}", g(i59o.group(1)), "same sign in the replication"),
     row("Main gain, splits 5--9", "R", est(r59, 1), f"{r59.group(6)}/{r59.group(7)}", g(r59o.group(2)), "retest round"),
     row("Without task-splits whose validation folds miss a class", "S", est(cl, 1), f"{cl.group(5)}/{cl.group(6)}", g(clo.group(2)), "missing-class sensitivity"),
     row("Balanced accuracy", "S", est(mt["BA"]), f"{mt['BA'].group(4)}/{mt['BA'].group(5)}", "--", "metric sensitivity"),
     row("G-mean", "S", est(mt["Gmean"]), f"{mt['Gmean'].group(4)}/{mt['Gmean'].group(5)}", "--", "metric sensitivity"),
     row("Three learner seeds, mean", "S", f"{g(sd.group(2))} $[{float(sd.group(5)):+.2f}, {float(sd.group(6)):+.2f}]$", f"{sd.group(4)}/{sd.group(1)}", g(sdo.group(2)), "seed stability"),
     row("Tuned minus fixed learner settings (34 tasks)", "S", f"{g(tu.group(1))} $[{float(tu.group(2)):+.2f}, {float(tu.group(3)):+.2f}]$", f"{tu.group(4)} up, {tu.group(5)} down", g(tuo.group(1)),
         f"$p={tu.group(6)}$; exploratory, committee re-selected"),
     row("With the excluded dataset", "S", est(ex, 1), f"{ex.group(6)}/{ex.group(7)}", g(exo.group(2)), "Supplementary Section~S2"),
     r"\bottomrule", r"\end{tabular}"]
(OUT / "tab_robust_summary.tex").write_text("\n".join(L) + "\n")
print((OUT / "tab_robust_summary.tex").read_text())


# tab_kernel.tex: convolution-kernel baselines and contracted HC2
import csv  # noqa: E402
KROW = [("multirocket|raw_short", "MultiRocket, 20 raw rows"), ("multirocket|hybrid", "MultiRocket, 20 rows + short summaries"),
        ("multirocket_selected", "MultiRocket, selected by OOF F1"), ("hydra|raw_short", "Hydra, 20 raw rows"),
        ("hydra|hybrid", "Hydra, 20 rows + short summaries"), ("hydra_selected", "Hydra, selected by OOF F1"),
        ("hydramr|raw_short", "Hydra--MultiRocket, 20 raw rows"), ("hydramr|hybrid", "Hydra--MultiRocket, 20 rows + short summaries"),
        ("hydramr_selected", "Hydra--MultiRocket, selected by OOF F1"), ("kernel_selected", "Best of 12 kernel configurations")]
if (EV / "kernel_contrasts.csv").exists() and (EV / "hc2_contrasts.csv").exists():
    K = {(r["comparator"], r["subset"]): r for f in ("kernel_contrasts.csv", "hc2_contrasts.csv") for r in csv.DictReader(open(EV / f))}
    cell = lambda r: f"{g(r['mean'])} $[{float(r['lo']):+.2f}, {float(r['hi']):+.2f}]$, {r['positive']}/{r['n_datasets']}"  # noqa: E731
    ph = lambda r: "$<10^{-4}$" if float(r["p_holm"] or r["p_wilcoxon"]) < 1e-4 else f"${float(r['p_holm'] or r['p_wilcoxon']):.3f}$"  # noqa: E731
    L = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
         r"\textbf{HiCLE minus} & \textbf{All tasks} & $p_{\mathrm{Holm}}$ & \textbf{New units} & \textbf{Later periods} \\", r"\midrule",
         r"\multicolumn{5}{@{}l}{\textit{MiniRocket, three seeds, 167 tasks (Holm family of 3)}} \\"]
    RC = {(r["comparator"], r["subset"]): r for r in csv.DictReader(open(EV / "rocket_contrasts.csv"))}
    for key, lab in (("minirocket|raw_short", "MiniRocket, 20 raw rows"), ("minirocket|hybrid", "MiniRocket, 20 rows + short summaries"),
                     ("minirocket_selected", "MiniRocket, selected by OOF F1")):
        L.append(f"{lab} & {cell(RC[(key, 'all')])} & {ph(RC[(key, 'all')])} & {cell(RC[(key, 'unit')])} & {cell(RC[(key, 'time')])} \\\\")
    L += [r"\midrule", r"\multicolumn{5}{@{}l}{\textit{Convolution-kernel baselines, seed 20118, 167 tasks (Holm family of 10)}} \\"]
    for key, lab in KROW:
        L.append(f"{lab} & {cell(K[(key, 'all')])} & {ph(K[(key, 'all')])} & {cell(K[(key, 'unit')])} & {cell(K[(key, 'time')])} \\\\")
    h = K[("hc2_contracted", "all")]
    L += [r"\midrule", rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{Contracted HIVE-COTE 2.0, seed 20118, {h['n_tasks']} tasks with a result ({h['missing_tasks']} failed in the shapelet module)}}}} \\",
          f"Single contracted configuration & {cell(h)} & {ph(h)} & {cell(K[('hc2_contracted', 'unit')])} & {cell(K[('hc2_contracted', 'time')])} \\\\",
          r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_kernel.tex").write_text("\n".join(L) + "\n"); print((OUT / "tab_kernel.tex").read_text())
