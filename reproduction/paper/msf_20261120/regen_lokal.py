"""Regeneration of the main numbers after the fold correction and fold-local preprocessing (protocol fixed on 5 December 2026), from stored
predictions only. MODE=asli reproduces the frozen main version from the original caches (gate: it must give the
published numbers); MODE=lokal swaps in the corrected out-of-fold predictions:
  unit splits  OOF from <work>/zoo_lokal (fold-local C3, R5 folds), TEST from <work>/zoo (unchanged)
  time splits  forward-chaining OOF from <work>/zoo_maju (already fold-local), TEST from <work>/zoo
  fusion       unit splits: members' OOF from <work>/out/tabpfn_lokal, TEST members unchanged
  AutoGluon bagged on blocked folds: the six R5 splits from <work>/out/ag_grp_lokal
Rules per task (same tie order as the earlier rule-selection scripts): main = top5u (28 candidates by OOF F1); selected single;
S1 = top 5 within the selected single's scale; S2 = best OOF-F1 committee of 5 within one scale; fixed joint_hgb.
Factorial (new units): cells A-D with random (zoo_rnd / zoo_rnd_lokal) vs blocked OOF and 7 short vs 28 candidates.
Contrasts: per-dataset mean over splits, bootstrap over datasets (5000 draws, a fresh generator with seed 20261120 per
contrast), Wilcoxon. Output regen_<MODE>/per_task.csv, regen_<MODE>/contrasts.csv. Usage: MODE=asli|lokal python regen_lokal.py"""
import csv
import itertools
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.argv[1:] = ["0-4+f3"]
import analisis_gabungan as AG  # noqa: E402
from analisis_gabungan import f1  # noqa: E402
from analisis_ambang import threshold  # noqa: E402
from analisis_msf import G3, choose  # noqa: E402
from msf_e import score  # noqa: E402

MODE = os.environ.get("MODE", "asli"); R = AG.R; OUT = R / os.environ.get("HICLE_REGEN", f"regen_{MODE}"); OUT.mkdir(exist_ok=True)
MACRO = os.environ.get("HICLE_METRIK") == "macro"  # AutoGluon comparators retrained with eval_metric=f1_macro on two-class tasks (<variant>_m)
L = ("hgb", "hgbw", "lgb", "lgbw", "et", "rfw", "lrw"); ALL = [f"{s}_{l}" for s in ("short", "long", "joint", "shortu") for l in L]
SHORT = [f"short_{l}" for l in L]
WORK = {"dev": R, "con": R / "con", "kts": R / "kts", "f2": R / "f2", "f3": R / "f3", "f4": R / "f4"}
R5 = {"stdbc_o0", "stdbc_o1", "stdbc_o2", "stdbc_o3", "stdbc_o4", "edbc_o5"}


def work(sname, rnd):
    return WORK[sname] if rnd != "s59" or sname == "f4" else R / f"{sname}_s59"


def order(y, Z, c, key="oof", mask=None, names=ALL):
    m = slice(None) if mask is None else mask
    fo = {k: score(y[m], Z[k][key][m], c) for k in names}
    return sorted(names, key=lambda k: (-fo[k], ALL.index(k))), fo


def committee_f1(test, sel, yte, c):
    P = sum(test[k] for k in sel) / len(sel); return f1(yte, c[P.argmax(1)], len(c))


def rules(oofZ, testZ, y, yte, c, mask=None):
    o, fo = order(y, oofZ, c, mask=mask); best = o[0]; sc = best.split("_")[0]
    m = slice(None) if mask is None else mask
    within = [k for k in o if k.split("_")[0] == sc][:5]
    bestS2, bv = None, -1
    for s in ("short", "long", "joint", "shortu"):
        cs = [k for k in ALL if k.startswith(s + "_")]
        for comb in itertools.combinations(cs, 5):
            v = score(y[m], sum(oofZ[k]["oof"][m] for k in comb) / 5, c)
            if v > bv + 1e-12:
                bestS2, bv = list(comb), v
    T = {k: testZ[k]["test"] for k in ALL}
    return dict(main=committee_f1(T, o[:5], yte, c), selected=committee_f1(T, [best], yte, c), S1=committee_f1(T, within, yte, c),
                S2=committee_f1(T, bestS2, yte, c), fixed=committee_f1(T, ["joint_hgb"], yte, c), main_members="+".join(o[:5]), selected_member=best)


def fusion(W, t, head_oof):
    """task_scores of analisis_gabungan with the OOF members from head_oof and the TEST members of head tabpfn."""
    cfg = next((v for v in AG.SETS.values() if v["work"] == W), None)
    m = np.load(W / "out" / head_oof / f"{t}.npz"); c = m["classes"]; y = m["y_test"]
    if cfg is not None and "short" in cfg:
        fs, ks = cfg["short"](t, "tabpfn"); fl, kl = cfg["long"](t, "tabpfn"); ps, pl = np.load(fs)[ks], np.load(fl)[kl]
    else:
        a = np.load(W / "members" / "tabpfn" / f"{t}.npz"); ps, pl = a["prob_short"], a["prob_long"]
    union_test = np.load(W / "out" / "tabpfn" / f"{t}.npz")["union_test"]
    oof = [m["oof_short"], m["oof_long"], m["oof_union"]]; test = [ps, pl, union_test]; w = choose(G3, oof, m["y_train"], c)
    Fo = sum(w[i] * oof[i] for i in range(3)); Ft = sum(w[i] * test[i] for i in range(3)); thr = None
    if len(c) == 2:
        pos = m["y_train"] == c[1]; thr = threshold(Fo[:, 1], pos.astype(int))
        if (Fo.argmax(1) == 1).mean() >= 0.5 * pos.mean():
            thr = None
    pred = c[(Ft[:, 1] >= thr).astype(int)] if thr is not None else c[Ft.argmax(1)]
    return f1(y, pred, len(c))


def ag(W, t, m):
    p = W / "out" / m / f"{t}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    if MACRO and len(z["classes"]) == 2:  # two-class task: the macro-F1 retrained comparator (R5 blocked folds: ag_grp_m was fitted on folds_lokal)
        pm = W / "out" / (("ag_grp" if m.startswith("ag_grp") else m) + "_m") / f"{t}.npz"
        assert pm.exists(), f"{t}: missing {pm}"
        z = np.load(pm)
    return f1(z["y"], z["classes"][z["prob"].argmax(1)], len(z["classes"]))


def boot(x):
    rng = np.random.default_rng(20261120); bm = [rng.choice(x, len(x)).mean() for _ in range(5000)]
    return float(np.quantile(bm, .025)), float(np.quantile(bm, .975))


if __name__ == "__main__":
    base = list(csv.DictReader(open(R / "versi_utama" / "per_task.csv"))); rows = []
    for r in base:
        rnd, t, ds, proto = r["round"], r["task"], r["dataset"], r["protocol"]
        sname = next(s for s in WORK if (work(s, rnd) / "zoo" / t).is_dir())
        W = work(sname, rnd); Zt = {k: np.load(W / "zoo" / t / f"{k}.npz") for k in ALL}; z0 = Zt[ALL[0]]
        y, c, yte = z0["y_train"], z0["classes"], z0["y_test"]
        if proto == "time":
            Zo = {k: np.load(W / "zoo_maju" / t / f"{k}.npz") for k in ALL}; mask = Zo[ALL[0]]["val"]
        else:
            src = "zoo_lokal" if MODE == "lokal" else "zoo"; Zo = {k: np.load(W / src / t / f"{k}.npz") for k in ALL}; mask = None
            assert np.array_equal(Zo[ALL[0]]["y_train"], y)
        d = dict(round=rnd, dataset=ds, protocol=proto, task=t, **rules(Zo, Zt, y, yte, c, mask))
        d["ag_short"], d["ag_tpf"] = ag(W, t, "ag_short"), ag(W, t, "ag_tpf")
        d["ag_grp"] = ag(W, t, "ag_grp_lokal") if (MODE == "lokal" and t in R5) else ag(W, t, "ag_grp")
        if d["ag_short"] is None and rnd == "29" and sname == "dev":
            d["ag_short"] = float(r["ag_short"])
        head = "tabpfn_lokal" if (MODE == "lokal" and proto == "unit") else "tabpfn"
        try:
            d["v2_tpf"] = fusion(W, t, head) if (W / "out" / head / f"{t}.npz").exists() else (float(r["v2_tpf"]) if r["v2_tpf"] else None)
        except FileNotFoundError:
            d["v2_tpf"] = float(r["v2_tpf"]) if r["v2_tpf"] else None
        d["published_main"] = float(r["main"])
        # factorial on new units: random vs blocked OOF x 7 short vs 28 candidates, TEST of the blocked zoo
        rs = W / ("zoo_rnd_lokal" if MODE == "lokal" else "zoo_rnd") / t
        if proto == "unit" and rs.is_dir() and len(list(rs.glob("*.npz"))) == 28:
            Zr = {k: np.load(rs / f"{k}.npz") for k in ALL}; T = {k: Zt[k]["test"] for k in ALL}
            d.update(A=committee_f1(T, order(y, Zr, c, names=SHORT)[0][:5], yte, c), B=committee_f1(T, order(y, Zo, c, names=SHORT)[0][:5], yte, c),
                     C=committee_f1(T, order(y, Zr, c)[0][:5], yte, c), D=committee_f1(T, order(y, Zo, c)[0][:5], yte, c))
        rows.append(d)
    keys = list(dict.fromkeys(k for d in rows for k in d))
    with open(OUT / "per_task.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    SUB = {"gabungan 34": lambda d: d["round"] in ("29", "f4") and d["dataset"] != "dsadc", "5-9": lambda d: d["round"] == "s59",
           "0-4+F3": lambda d: d["round"] == "29"}
    CON = [("main", b) for b in ("ag_tpf", "ag_short", "ag_grp", "v2_tpf", "fixed", "selected", "S1", "S2")]
    out = []
    for sname, keep in SUB.items():
        for a, b in CON + [("interaction", None)]:
            for prot in ("all", "unit", "time"):
                D = defaultdict(list)
                for d in rows:
                    if not keep(d) or (prot != "all" and d["protocol"] != prot):
                        continue
                    if a == "interaction":
                        if "A" in d:
                            D[d["dataset"]].append((d["D"] - d["B"]) - (d["C"] - d["A"]))
                    elif d.get(b) is not None:
                        D[d["dataset"]].append(d[a] - d[b])
                if len(D) < 2:
                    continue
                x = np.array([np.mean(v) for v in D.values()]); lo, hi = boot(x)
                out.append(dict(set=sname, contrast=f"{a}-{b}" if b else a, subset=prot, n=len(x), mean=round(float(x.mean()), 2),
                                median=round(float(np.median(x)), 2), positive=int((x > 0).sum()), lo=round(lo, 2), hi=round(hi, 2),
                                p_wilcoxon=round(float(wilcoxon(x).pvalue), 4) if np.any(x != 0) else 1.0))
    with open(OUT / "contrasts.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    for o in out:
        if o["subset"] == "all" or o["contrast"] == "interaction":
            print(o)
