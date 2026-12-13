"""Summary of the Monte Carlo simulation (ws/hasil/MC): per condition, mean interaction I with a 95% percentile
bootstrap interval over replicates (independent synthetic data sets, 10,000 draws, seed 1), share of replicates with
I > 0, realized gains B - A (rnd) and D - C (blk), and long-context or joint members among five under each scheme.
Output ws/analisis_mc.txt and ws/analisis_mc.csv."""
import csv
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
ORDER = [("units10", "TRAIN units", 10), ("centre", "TRAIN units", 20), ("units50", "TRAIN units", 50), ("units100", "TRAIN units", 100),
         ("het_u0", "unit heterogeneity", 0.0), ("centre", "unit heterogeneity", 0.75), ("het_u15", "unit heterogeneity", 1.5),
         ("noise_e03", "channel noise", 0.3), ("centre", "channel noise", 1.0), ("noise_e20", "channel noise", 2.0)]
D = defaultdict(list)
for f in glob.glob(str(H / "hasil/MC/*.json")):
    d = json.load(open(f)); D[d["condition"]].append(d)


def ci(x):
    b = np.random.default_rng(1).choice(x, (10000, len(x))).mean(1); return np.percentile(b, 2.5), np.percentile(b, 97.5)


out, rows = [], []
for cond, factor, level in ORDER:
    v = D[cond]; I = np.array([d["I"] for d in v]); lo, hi = ci(I)
    gr = np.array([d["cells"]["B"] - d["cells"]["A"] for d in v]); gb = np.array([d["cells"]["D"] - d["cells"]["C"] for d in v])
    mr = np.mean([d["catch22_members_rnd"] for d in v]); mb = np.mean([d["catch22_members_blk"] for d in v])
    rows.append([factor, level, len(v), I.mean(), lo, hi, (I > 0).mean(), gr.mean(), gb.mean(), mr, mb])
    out.append(f"{factor:20s} {level:>5} R={len(v)} I={I.mean():+.2f} [{lo:+.2f},{hi:+.2f}] I>0 {100*(I>0).mean():.0f}% "
               f"gain rnd {gr.mean():+.2f} blk {gb.mean():+.2f} long/joint members rnd {mr:.2f} blk {mb:.2f}")
print("\n".join(out)); (H / "analisis_mc.txt").write_text("\n".join(out) + "\n")
with open(H / "analisis_mc.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["factor", "level", "R", "I", "lo", "hi", "share_pos", "gain_rnd", "gain_blk", "members_rnd", "members_blk"]); w.writerows(rows)
