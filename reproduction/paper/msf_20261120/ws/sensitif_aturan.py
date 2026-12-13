"""Committee size, learner pool, and scale pool of HiCLE, from stored predictions only (no training).
For every task of a round, candidates are ranked by OOF macro-F1 (unit: zoo_lokal, time: zoo_maju, as in the main
version) and the committee averages the TEST probabilities (zoo) of the K best. Variants:
  K = 1..28 with all 28 candidates; learner pools: each learner left out, boosting only, trees only;
  scale pools: every non-empty subset of the four scales (K = 5).
Differences to the main rule (K = 5, 28 candidates) are averaged within a dataset, then over datasets, with a 95%
percentile bootstrap over datasets (10,000 draws, seed 1). Usage: HICLE_METRIK=macro python ws/sensitif_aturan.py
Output ws/sensitif_aturan.txt and ws/sensitif_aturan_per_task.csv."""
import csv
import itertools
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("HICLE_METRIK", "macro"); os.environ.setdefault("MODE", "lokal"); os.environ.setdefault("HICLE_REGEN", "regen_macro")
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent))
import numpy as np  # noqa: E402
import regen_lokal as RL  # noqa: E402

S = ("short", "long", "joint", "shortu"); L = RL.L
ROUNDS = {"29": "development (splits 0-4)", "s59": "retest (splits 5-9)"}


def committee(names, Zo, Zt, y, yte, c, mask, k):
    o = RL.order(y, Zo, c, mask=mask, names=names)[0]
    return RL.committee_f1({n: Zt[n]["test"] for n in names}, o[:k], yte, c)


variants = {f"K={k}": (RL.ALL, k) for k in (1, 2, 3, 4, 5, 6, 7, 10, 14, 28)}
for l in L:
    variants[f"without {l}"] = ([n for n in RL.ALL if not n.endswith("_" + l)], 5)
variants["boosting only (hgb, hgbw, lgb, lgbw)"] = ([n for n in RL.ALL if n.split("_", 1)[1] in ("hgb", "hgbw", "lgb", "lgbw")], 5)
variants["trees only (no lrw)"] = ([n for n in RL.ALL if not n.endswith("_lrw")], 5)
for r in range(1, 5):
    for sub in itertools.combinations(S, r):
        variants["scales " + "+".join(sub)] = ([n for n in RL.ALL if n.split("_")[0] in sub], 5)

if __name__ == "__main__":
    base = [r for r in csv.DictReader(open(H.parent / "regen_macro" / "per_task.csv")) if r["round"] in ROUNDS]
    rows = []
    for r in base:
        rnd, t, proto = r["round"], r["task"], r["protocol"]
        sname = next(s for s in RL.WORK if (RL.work(s, rnd) / "zoo" / t).is_dir()); W = RL.work(sname, rnd)
        Zt = {k: np.load(W / "zoo" / t / f"{k}.npz") for k in RL.ALL}; z0 = Zt[RL.ALL[0]]; y, c, yte = z0["y_train"], z0["classes"], z0["y_test"]
        if proto == "time":
            Zo = {k: np.load(W / "zoo_maju" / t / f"{k}.npz") for k in RL.ALL}; mask = Zo[RL.ALL[0]]["val"]
        else:
            Zo = {k: np.load(W / "zoo_lokal" / t / f"{k}.npz") for k in RL.ALL}; mask = None
        d = dict(round=rnd, dataset=r["dataset"], task=t, protocol=proto)
        for v, (names, k) in variants.items():
            d[v] = committee(names, Zo, Zt, y, yte, c, mask, k)
        assert abs(d["K=5"] - float(r["main"])) < 1e-6, (t, d["K=5"], r["main"])
        rows.append(d)
    with open(H / "sensitif_aturan_per_task.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    out = []
    for rnd, lab in ROUNDS.items():
        out.append(f"== {lab}, difference to the main rule (K=5, 28 candidates), macro-F1 points")
        for v in variants:
            by = defaultdict(list)
            for d in rows:
                if d["round"] == rnd:
                    by[d["dataset"]].append(d[v] - d["K=5"])
            x = np.array([np.mean(a) for a in by.values()]); b = np.random.default_rng(1).choice(x, (10000, len(x))).mean(1)
            out.append(f"{v:42s} {x.mean():+6.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]  higher {(x > 0).sum():2d}/{len(x)}  lower {(x < 0).sum():2d}/{len(x)}")
    print("\n".join(out)); (H / "sensitif_aturan.txt").write_text("\n".join(out) + "\n")
