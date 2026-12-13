"""Per-dataset values of the new-unit factorial behind main-text Fig. 6: realized gain under random-row and
unit-withholding folds, interaction Gamma, and its selection and aggregation terms (development round), and the three
first quantities on retest. Each value is a mean over splits of one dataset; the last row is the mean over datasets.
Inputs: regen_macro/per_task.csv (cells; file order A random/P0, B unit/P0, C random/P1, D unit/P1) and
regen_macro/teori_per_task.csv (pair short->four; regimes random and aligned). Output: tables/tab_factorial_per_dataset.tex."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
OUT = H / "../outputs/tables/tab_factorial_per_dataset.tex"
NAME = {"edbc": "European ST-T", "eicuc": "eICU", "incartc": "MIT-BIH INCART", "mitdb": "MIT-BIH Arrhythmia",
        "physiolos": "PhysioNet 2012", "stdbc": "MIT-BIH ST Change", "svdbc": "MIT-BIH SVDB", "harc": "UCI HAR",
        "mhealthc": "MHEALTH", "pamap2c": "PAMAP2", "alfa": "ALFA UAV", "turbofana": "C-MAPSS FD001",
        "turbofanb": "C-MAPSS FD002", "cmapssc": "C-MAPSS FD003", "cmapssd": "C-MAPSS FD004", "scaniac": "SCANIA Component X"}
cells = [x for x in csv.DictReader(open(H / "regen_macro/per_task.csv")) if x["A"]]
terms = {(x["task"], x["regime"]): x for x in csv.DictReader(open(H / "regen_macro/teori_per_task.csv")) if x["pair"] == "short->four"}
V = defaultdict(lambda: defaultdict(list))
for x in cells:
    rd = "dev" if int(x["task"].rsplit("_o", 1)[1]) < 5 else "ret"
    a, b, c, d = (float(x[k]) for k in "ABCD")
    k = (rd, x["dataset"])
    V[k]["rnd"].append(c - a); V[k]["unit"].append(d - b); V[k]["G"].append((d - b) - (c - a))
    r, u = terms[(x["task"], "random")], terms[(x["task"], "aligned")]
    V[k]["sel"].append(float(r["dR"]) - float(u["dR"])); V[k]["agg"].append(float(u["dB"]) - float(r["dB"]))
fm = lambda v: f"${v:+.2f}$"  # noqa: E731
mean = lambda rd, c: np.mean([np.mean(V[k][c]) for k in V if k[0] == rd])  # noqa: E731
lines = [r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
         r" & \multicolumn{5}{c}{\textbf{Development, splits 0--4}} & \multicolumn{3}{c}{\textbf{Retest, splits 5--9}} \\",
         r"\cmidrule(lr){2-6}\cmidrule(l){7-9}",
         r"\textbf{Dataset} & random-row & unit-withholding & $\Gamma$ & selection & aggregation & random-row & unit-withholding & $\Gamma$ \\", r"\midrule"]
for code, name in NAME.items():
    dv = [fm(np.mean(V[("dev", code)][c])) for c in ("rnd", "unit", "G", "sel", "agg")]
    rt = [fm(np.mean(V[("ret", code)][c])) for c in ("rnd", "unit", "G")] if ("ret", code) in V else ["--"] * 3
    lines.append(f"{name} & " + " & ".join(dv + rt) + r" \\")
lines += [r"\midrule", "Mean over datasets & " + " & ".join([fm(mean("dev", c)) for c in ("rnd", "unit", "G", "sel", "agg")]
                                                         + [fm(mean("ret", c)) for c in ("rnd", "unit", "G")]) + r" \\",
          r"\bottomrule", r"\end{tabular}"]
OUT.write_text("\n".join(lines) + "\n")
print(OUT); print(lines[-3])
