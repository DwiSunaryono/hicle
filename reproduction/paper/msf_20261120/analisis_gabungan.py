"""Pooled analysis of MSF v2 over all evaluated datasets (DEV 7, CON 6, KTS 6, F2 5). Per task: F1 of v2 (cvw3 weights +
guarded inner threshold, frozen version 2), v1, short, long, union, AutoGluon C3+STATE and AutoGluon union. Per dataset:
mean over splits. Across datasets, per head and contrast: mean, median, datasets positive, exact sign-flip p (or 20000
random sign flips when n > 20), Wilcoxon signed-rank p, and a bootstrap 95 % interval over datasets (seed 20261120).
Non-inferiority vs AutoGluon C3+STATE: lower interval bound > -1 pp. Holm over the contrasts of one head. Subgroups by
split protocol (unit / time). Output gabungan/per_dataset.csv, gabungan/contrasts.csv.
Usage: python analisis_gabungan.py [splits]   (splits: "0-4" default; "5-9" for the seed-robustness splits; "f3" for the
fresh set F3 alone; "0-4+f3" for the 24 datasets plus F3)"""
import csv
import glob
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

R = Path(__file__).resolve().parent; E = R.parent; SPL = sys.argv[1] if len(sys.argv) > 1 else "0-4"
sys.argv[1:] = ["hgb"]  # analisis_msf reads a head at import
from analisis_ambang import threshold  # noqa: E402
from analisis_msf import G3, choose, f1  # noqa: E402

KS = range(5, 10) if SPL == "5-9" else range(0, 5); SUF = {"0-4": "", "5-9": "_s59", "f3": "_f3", "0-4+f3": "_29"}[SPL]
SETS = {"dev": dict(work=R, short=lambda t, h: (E / "shared_c3_20261119/results" / f"{t}.c3_state.{h}.npz", "prob"),
                    long=lambda t, h: (E / "con_c3_20261119/posthoc_catch22xg/dev" / f"{t}.catch22_xg_state.{h}.npz", "prob"),
                    ags=lambda t: E / "shared_c3_20261119/results" / f"{t}.c3_state.autogluon.npz", data=Path(str(Path(__file__).resolve().parents[1]) + "/panels")),
        "con": dict(work=R / "con", short=lambda t, h: (E / "con_c3_20261119/results" / f"{t}.c3_state.{h}.npz", "prob"),
                    long=lambda t, h: (E / "con_c3_20261119/posthoc_catch22xg/con" / f"{t}.catch22_xg_state.{h}.npz", "prob"),
                    ags=lambda t: R / "con/out/ag_short" / f"{t}.npz", data=E / "con_c3_20261119/data"),
        "kts": dict(work=R / "kts", data=R / "kts/data"), "f2": dict(work=R / "f2", data=R / "f2/data")}
if SPL == "5-9":  # seed-robustness splits: every set runs in its own *_s59 work folder with members/
    SETS = {k: dict(work=R / f"{k}_s59", data=v["data"]) for k, v in SETS.items()}
F3 = dict(work=R / "f3", data=R / "f3/data")
if SPL == "f3":
    SETS = {"f3": F3}
elif SPL == "0-4+f3":
    SETS["f3"] = F3
CONTR = [("v2", "ag_short"), ("v2", "short"), ("v2", "long"), ("v2", "ag_union"), ("v2", "v1"), ("ag_union", "ag_short")]


def task_scores(cfg, task, head):
    W = cfg["work"]; m = np.load(W / "out" / head / f"{task}.npz"); c = m["classes"]; y = m["y_test"]
    if "short" in cfg:
        fs, ks = cfg["short"](task, head); fl, kl = cfg["long"](task, head); ps, pl = np.load(fs)[ks], np.load(fl)[kl]; ag = np.load(cfg["ags"](task))["prob"]
    else:
        a = np.load(W / "members" / head / f"{task}.npz"); ps, pl = a["prob_short"], a["prob_long"]; ag = np.load(W / "out/ag_short" / f"{task}.npz")["prob"]
    au = np.load(W / "out/ag" / f"{task}.npz")["prob"]
    oof = [m["oof_short"], m["oof_long"], m["oof_union"]]; test = [ps, pl, m["union_test"]]; w = choose(G3, oof, m["y_train"], c)
    Fo = sum(w[i] * oof[i] for i in range(3)); Ft = sum(w[i] * test[i] for i in range(3)); t = None
    if len(c) == 2:
        pos = m["y_train"] == c[1]; t = threshold(Fo[:, 1], pos.astype(int))
        if (Fo.argmax(1) == 1).mean() >= 0.5 * pos.mean():
            t = None
    P = {"v2": c[(Ft[:, 1] >= t).astype(int)] if t is not None else c[Ft.argmax(1)], "v1": c[Ft.argmax(1)], "short": c[ps.argmax(1)], "long": c[pl.argmax(1)],
         "union": c[m["union_test"].argmax(1)], "ag_short": c[ag.argmax(1)], "ag_union": c[au.argmax(1)]}
    return {k: f1(y, v, len(c)) for k, v in P.items()}


def signflip(d, rng):
    n = len(d); obs = abs(d.mean())
    if n <= 20:
        S = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
    else:
        S = rng.choice([-1, 1], size=(20000, n))
    return float((np.abs((S * d).mean(1)) >= obs - 1e-12).mean())


if __name__ == "__main__":
    O = R / f"gabungan{SUF}"; O.mkdir(exist_ok=True); rows = []; fails = []
    for head in ("hgb", "tabpfn"):
        for sname, cfg in SETS.items():
            names = sorted({os.path.basename(f).rsplit("_o", 1)[0] for f in glob.glob(str(cfg["work"] / "folds" / "*.npz"))})
            for ds in names:
                sc = []
                for k in KS:
                    task = f"{ds}_o{k}"
                    if not (cfg["work"] / "folds" / f"{task}.npz").exists():
                        continue
                    try:
                        sc.append(task_scores(cfg, task, head))
                    except (FileNotFoundError, KeyError) as e:
                        fails.append(f"{head} {sname} {task} {type(e).__name__}")
                if sc:
                    proto = str(np.load(cfg["data"] / f"{ds}.npz", allow_pickle=True)["split"])
                    rows.append(dict(head=head, set=sname, dataset=ds, protocol=proto, splits=len(sc), **{k: float(np.mean([s[k] for s in sc])) for k in sc[0]}))
    with open(O / "per_dataset.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    rng = np.random.default_rng(20261120); out = []
    for head in ("hgb", "tabpfn"):
        for sub, keep in (("all", lambda r: True), ("unit", lambda r: r["protocol"] == "unit"), ("time", lambda r: r["protocol"] == "time"),
                          ("non-dev", lambda r: r["set"] != "dev")):
            H = [r for r in rows if r["head"] == head and keep(r)]
            if len(H) < 3:
                continue
            res = []
            for a, b in CONTR:
                d = np.array([r[a] - r[b] for r in H]); bm = np.array([rng.choice(d, len(d)).mean() for _ in range(5000)])
                res.append(dict(head=head, subset=sub, contrast=f"{a}-{b}", n=len(d), mean=float(d.mean()), median=float(np.median(d)), positive=int((d > 0).sum()),
                                lo=float(np.quantile(bm, .025)), hi=float(np.quantile(bm, .975)), p_signflip=signflip(d, rng),
                                p_wilcoxon=float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0, noninferior_1pp=bool(np.quantile(bm, .025) > -1)))
            order = np.argsort([r["p_wilcoxon"] for r in res]); m = len(res); running = 0
            for rank, i in enumerate(order):
                running = max(running, min(1, (m - rank) * res[i]["p_wilcoxon"])); res[i]["p_wilcoxon_holm"] = running
            out += res
    with open(O / "contrasts.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(out[0])); wr.writeheader(); wr.writerows(out)
    for r in out:
        print(f"{r['head']:6s} {r['subset']:7s} {r['contrast']:17s} n={r['n']:2d} mean {r['mean']:+6.2f} med {r['median']:+6.2f} pos {r['positive']:2d} CI [{r['lo']:+5.2f};{r['hi']:+5.2f}] "
              f"pW {r['p_wilcoxon']:.4f} holm {r['p_wilcoxon_holm']:.4f} NI1 {r['noninferior_1pp']}")
    print("failures:", fails or "none")
