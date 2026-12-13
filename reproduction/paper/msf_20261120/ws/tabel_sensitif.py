"""LaTeX table of committee size, learner pool, and scale pool sensitivity (from ws/sensitif_aturan_per_task.csv):
mean over datasets of (variant - main rule), 95% bootstrap interval, datasets lower than the main rule.
Output outputs/tables/tab_sens_rule.tex."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
OUT = H.parent / "../outputs/tables/tab_sens_rule.tex"
rows = list(csv.DictReader(open(H / "sensitif_aturan_per_task.csv")))
LE = {"hgb": "HGB", "hgbw": "HGB, class-weighted", "lgb": "LightGBM", "lgbw": "LightGBM, class-weighted", "et": "ExtraTrees",
      "rfw": "random forest", "lrw": "logistic regression"}
SC = {"short": "short", "long": "long", "joint": "joint", "shortu": "unit-normalized"}
BLOCKS = [("Committee size $K$ (28 candidates)", [(f"K={k}", f"$K={k}$") for k in (1, 2, 3, 4, 6, 7, 10, 14, 28)]),
          ("Learner pool ($K=5$, four scales)", [(f"without {l}", f"without {n}") for l, n in LE.items()]
           + [("boosting only (hgb, hgbw, lgb, lgbw)", "HGB and LightGBM only")]),
          ("Scale pool ($K=5$, seven learners)", [("scales " + s, f"{n} only") for s, n in SC.items()]
           + [("scales short+joint+shortu", "without long"), ("scales short+long+shortu", "without joint"),
              ("scales long+joint+shortu", "without short"), ("scales short+long+joint", "without unit-normalized")])]


def cell(v, rnd):
    by = defaultdict(list)
    for r in rows:
        if r["round"] == rnd:
            by[r["dataset"]].append(float(r[v]) - float(r["K=5"]))
    x = np.array([np.mean(a) for a in by.values()]); b = np.random.default_rng(1).choice(x, (10000, len(x))).mean(1)
    return f"${x.mean():+.2f}$ & $[{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]$ & {(x < 0).sum()}/{len(x)}"


lines = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccccc@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{Development (splits 0--4)} & \multicolumn{3}{c}{Retest (splits 5--9)} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}", r"Variant & Mean & 95\% interval & Lower & Mean & 95\% interval & Lower \\", r"\midrule"]
for head, items in BLOCKS:
    lines.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{{head}}}}} \\")
    for v, lab in items:
        lines.append(f"{lab} & {cell(v, '29')} & {cell(v, 's59')} \\\\")
lines += [r"\bottomrule", r"\end{tabular*}"]
OUT.write_text("\n".join(lines) + "\n"); print(OUT)
