"""MSF-E: a short FDE-style ensemble over the CPU zoo (msf_zoo.py), from stored predictions only. All choices use the
inner blocked out-of-fold (OOF) probabilities of TRAIN:
  M*   the candidate (scale x learner) with the highest OOF F1 (ties: the order of the zoo listing)
  E    greedy forward selection with replacement (Caruana et al. 2004) started from M*: at each step the candidate
       whose addition gives the highest OOF F1 of the averaged probabilities is added; stops at the first step
       without a gain or after STEPS additions
  ES   E with class-wise score scales: per class a multiplier from SCALES, chosen by coordinate ascent on the OOF F1
       (two passes); the scales are kept only if they raise the OOF F1 of E by more than MARGIN points
Variants: pool "cpu" (zoo only) and "cpu+tpf" (zoo plus the three stored TabPFN members of MSF). Per task the TEST F1 of
M*, E and ES and the members chosen. Output msfe<suffix>/per_task.csv. Usage: [MSF_EK=1] python msf_e.py [splits] (as analisis_gabungan)"""
import csv
import glob
import os
import sys

import numpy as np

import analisis_gabungan as AG  # reads the splits argument at import

K = os.environ.get("MSF_EK") == "1"  # use <work>/zoo_k/<task> (class-complete unit folds, buat_folds_k.py) where it exists
from analisis_gabungan import f1

STEPS = 15; SCALES = np.exp(np.linspace(-1.5, 1.5, 13)); MARGIN = 0.5


def score(y, P, c, s=None):
    return f1(y, c[(P * s if s is not None else P).argmax(1)], len(c))


def greedy(oof, y, c, start):
    sel = [start]; S = oof[start].copy(); best = score(y, S, c)
    for _ in range(STEPS):
        cand = [(score(y, (S + o) / (len(sel) + 1), c), k) for k, o in oof.items()]
        v, k = max(cand, key=lambda t: t[0])
        if v <= best + 1e-9:
            break
        sel.append(k); S = S + oof[k]; best = v
    return sel, best


def scales(P, y, c):
    s = np.ones(len(c)); best = score(y, P, c, s)
    for _ in range(2):
        for j in range(len(c)):
            for v in SCALES:
                t = s.copy(); t[j] = v; f = score(y, P, c, t)
                if f > best + 1e-9:
                    best, s = f, t
    return s, best


def tpf_members(cfg, task):
    W = cfg["work"]; m = np.load(W / "out" / "tabpfn" / f"{task}.npz")
    if "short" in cfg:
        fs, ks = cfg["short"](task, "tabpfn"); fl, kl = cfg["long"](task, "tabpfn"); ps, pl = np.load(fs)[ks], np.load(fl)[kl]
    else:
        a = np.load(W / "members" / "tabpfn" / f"{task}.npz"); ps, pl = a["prob_short"], a["prob_long"]
    return {"short_tpf": (m["oof_short"], ps), "long_tpf": (m["oof_long"], pl), "joint_tpf": (m["oof_union"], m["union_test"])}


def run(cand, y, yte, c):
    oof = {k: v[0] for k, v in cand.items()}; test = {k: v[1] for k, v in cand.items()}
    names = list(cand); ms = max(names, key=lambda k: (score(y, oof[k], c), -names.index(k)))
    sel, fE = greedy(oof, y, c, ms); Po = sum(oof[k] for k in sel) / len(sel); Pt = sum(test[k] for k in sel) / len(sel)
    s, fS = scales(Po, y, c); keep = fS > fE + MARGIN
    return {"mstar": score(yte, test[ms], c), "E": score(yte, Pt, c), "ES": score(yte, Pt, c, s if keep else None),
            "mstar_name": ms, "members": "+".join(sel), "n_members": len(set(sel)), "scales_kept": int(keep), "oof_E": fE}


if __name__ == "__main__":
    O = AG.R / f"msfe{'_k' if K else ''}{AG.SUF}"; O.mkdir(exist_ok=True); rows = []; miss = []
    for sname, cfg in AG.SETS.items():
        for f in sorted(glob.glob(str(cfg["work"] / "folds" / "*.npz"))):
            task = os.path.basename(f)[:-4]; k = int(task.rsplit("_o", 1)[1])
            if k not in AG.KS:
                continue
            zk = cfg["work"] / "zoo_k" / task
            zs = sorted(glob.glob(str((zk if K and zk.is_dir() else cfg["work"] / "zoo" / task) / "*.npz")))
            if len(zs) < 21:
                miss.append(f"{sname} {task} {len(zs)}"); continue
            Z = {os.path.basename(p)[:-4]: np.load(p) for p in zs}; z0 = next(iter(Z.values())); c = z0["classes"]; y = z0["y_train"]; yte = z0["y_test"]
            cpu = {n: (z["oof"], z["test"]) for n, z in Z.items()}
            ds = task.rsplit("_o", 1)[0]; proto = str(np.load(cfg["data"] / f"{ds}.npz", allow_pickle=True)["split"])
            base = dict(set=sname, dataset=ds, task=task, protocol=proto)
            rows.append(dict(base, pool="cpu", **run(cpu, y, yte, c)))
            try:
                T = tpf_members(cfg, task); assert all(len(v[0]) == len(y) for v in T.values())
                rows.append(dict(base, pool="cpu+tpf", **run({**cpu, **T}, y, yte, c)))
            except (FileNotFoundError, KeyError):
                miss.append(f"{sname} {task} tabpfn")
            print(task, *(f"{r['pool']} M*{r['mstar']:.1f} E{r['E']:.1f} ES{r['ES']:.1f} n{r['n_members']}" for r in rows[-2:]), flush=True)
    with open(O / "per_task.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print("missing:", miss or "none")
