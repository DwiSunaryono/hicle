"""Secondary numbers of the manuscript after the fold correction and fold-local preprocessing (protocol fixed on 5 December 2026), from stored
predictions only, on the corrected main version (regen_lokal.py, MODE=lokal). Covers what regen_lokal.py does not:
rounds table, scale-pool ablation (now on the corrected main version instead of the frozen one), interaction components
and long-context members, committee composition and learner removal, gain against comparator F1, datasets with a
negative gain, the 35-dataset value, fusion table, Holm adjustment of the comparator and ablation families, and the
deep, seed and tuned diagnostics (extension_seed_deep_20261130/eval_lokal). Same aggregation as regen_lokal.py:
task -> dataset mean -> unweighted mean over datasets; bootstrap over datasets, 5000 draws, seed 20261120.
Output regen_lokal/rinci_per_task.csv and regen_lokal/rinci.txt. Usage: python regen_lokal_rinci.py"""
import csv
import itertools
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

os.environ["MODE"] = "lokal"
import numpy as np  # noqa: E402
from scipy.stats import spearmanr, wilcoxon  # noqa: E402

import regen_lokal as RL  # noqa: E402

R = RL.R; OUT = R / os.environ.get("HICLE_REGEN", "regen_lokal"); EV = R / "extension_seed_deep_20261130" / os.environ.get("HICLE_EVAL", "eval_lokal")
L, ALL = RL.L, RL.ALL
POOLS = {"short": [f"short_{l}" for l in L], "shortu": [f"shortu_{l}" for l in L], "short+long+joint": [k for k in ALL if not k.startswith("shortu_")],
         "four scales": ALL, "joint": [f"joint_{l}" for l in L], "long": [f"long_{l}" for l in L]}
FAMILY = {"hgb": "hgb", "hgbw": "hgb", "lgb": "lgb", "lgbw": "lgb", "et": "et", "rfw": "rf", "lrw": "lr"}
UNVERIFIED = {"cicids_o0", "cicids_o1", "cicids_o2", "cicids_o3", "cicids_o4", "ghcnmyc_o0", "ghcnmyc_o3", "harc_o1", "harc_o4", "physiolos_o2", "retailc_o0", "retailc_o3", "stdbc_o2"}
lines = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); lines.append(s)


def summary(D):
    x = np.array([np.mean(v) for v in D.values()]); lo, hi = RL.boot(x)
    p = float(wilcoxon(x).pvalue) if len(x) > 1 and np.any(x != 0) else 1.0
    return dict(n=len(x), mean=x.mean(), median=float(np.median(x)), pos=int((x > 0).sum()), lo=lo, hi=hi, p=p)


def con(rows, fn, keep=lambda d: True):
    D = defaultdict(list)
    for d in rows:
        if keep(d):
            v = fn(d)
            if v is not None:
                D[d["dataset"]].append(v)
    return summary(D) if len(D) >= 2 else None


def fmt(s, ci=True):
    if s is None:
        return "n<2"
    c = f" [{s['lo']:+.2f}, {s['hi']:+.2f}]" if ci and s["n"] >= 3 else ""
    return f"n={s['n']:2d} {s['mean']:+.2f}{c} med {s['median']:+.2f} pos {s['pos']}/{s['n']} p={s['p']:.2g}"


def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for i, k in enumerate(o):
        run = max(run, (len(ps) - i) * ps[k]); adj[k] = min(1, run)
    return adj


if __name__ == "__main__":
    main = {(r["round"], r["task"]): r for r in csv.DictReader(open(OUT / "per_task.csv"))}
    rows = []
    for (rnd, t), r in main.items():
        sname = next(s for s in RL.WORK if (RL.work(s, rnd) / "zoo" / t).is_dir()); W = RL.work(sname, rnd)
        Zt = {k: np.load(W / "zoo" / t / f"{k}.npz") for k in ALL}; z0 = Zt[ALL[0]]; y, c, yte = z0["y_train"], z0["classes"], z0["y_test"]
        if r["protocol"] == "time":
            Zo = {k: np.load(W / "zoo_maju" / t / f"{k}.npz") for k in ALL}; mask = Zo[ALL[0]]["val"]
        else:
            Zo = {k: np.load(W / "zoo_lokal" / t / f"{k}.npz") for k in ALL}; mask = None
        T = {k: Zt[k]["test"] for k in ALL}
        d = dict(round=rnd, task=t, dataset=r["dataset"], protocol=r["protocol"])
        for k in ("main", "ag_tpf", "ag_short", "ag_grp", "v2_tpf", "fixed", "selected", "S1", "S2", "A", "B", "C", "D"):
            d[k] = float(r[k]) if r.get(k) not in (None, "") else None
        o, _ = RL.order(y, Zo, c, mask=mask); assert "+".join(o[:5]) == r["main_members"], t
        d["members"] = "+".join(o[:5])
        for name, pool in POOLS.items():
            d[f"pool:{name}"] = RL.committee_f1(T, RL.order(y, Zo, c, mask=mask, names=pool)[0][:5], yte, c)
        for l in L:
            d[f"drop:{l}"] = RL.committee_f1(T, RL.order(y, Zo, c, mask=mask, names=[k for k in ALL if not k.endswith("_" + l)])[0][:5], yte, c)
        rs = W / "zoo_rnd_lokal" / t
        if r["protocol"] == "unit" and rs.is_dir() and len(list(rs.glob("*.npz"))) == 28:
            Zr = {k: np.load(rs / f"{k}.npz") for k in ALL}
            d["nlong_random"] = sum(k.startswith("long_") for k in RL.order(y, Zr, c)[0][:5]); d["nlong_blocked"] = sum(k.startswith("long_") for k in o[:5])
        rows.append(d)
    keys = list(dict.fromkeys(k for d in rows for k in d))
    with open(OUT / "rinci_per_task.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)

    H = lambda d: d["round"] in ("29", "f4") and d["dataset"] != "dsadc"  # headline set, 34 datasets
    P = {"all": lambda d: True, "unit": lambda d: d["protocol"] == "unit", "time": lambda d: d["protocol"] == "time"}
    g = lambda a, b: (lambda d: d[a] - d[b] if d[a] is not None and d[b] is not None else None)

    say("# 1. Rounds, HiCLE - AutoGluon+TabPFN-3")
    for lab, keep in (("0-4 with fresh (29)", lambda d: d["round"] == "29"), ("5-9", lambda d: d["round"] == "s59"), ("confirmation, all", lambda d: d["round"] == "f4"),
                      ("confirmation, without excluded", lambda d: d["round"] == "f4" and d["dataset"] != "dsadc"), ("pooled 34", H), ("pooled 35 (with excluded)", lambda d: d["round"] in ("29", "f4"))):
        for pn, pf in P.items():
            s = con(rows, g("main", "ag_tpf"), lambda d: keep(d) and pf(d))
            if s:
                say(f"{lab:32s} {pn:4s} {fmt(s)}")
    say("\n# 2. Scale-pool ablation, pool committee - AutoGluon+TabPFN-3 (corrected main version)")
    for name in POOLS:
        out = []
        for rl, rk in (("0-4", "29"), ("5-9", "s59")):
            for pn in ("all", "unit", "time"):
                s = con(rows, g(f"pool:{name}", "ag_tpf"), lambda d: d["round"] == rk and P[pn](d)); out.append(f"{rl} {pn} {s['mean']:+.2f}")
        say(f"{name:18s} " + " | ".join(out))
    s = con(rows, g("pool:four scales", "main"), H); say("check four-scale pool = main:", fmt(s, ci=False))
    say("\n# 3. Interaction components (new units)")
    for lab, rk in (("0-4", ("29", "f4")), ("5-9", ("s59",))):
        keep = lambda d: d["round"] in rk and d["dataset"] != "dsadc" and d["A"] is not None
        s = con(rows, lambda d: (d["D"] - d["B"]) - (d["C"] - d["A"]), keep); say(f"{lab} interaction (D-B)-(C-A): {fmt(s)}")
        for nm, a, b in (("fold effect, short only (blocked short - random short)", "B", "A"), ("fold effect, four scales (blocked four - random four)", "D", "C"),
                         ("scale effect, random folds (random four - random short)", "C", "A"), ("scale effect, blocked folds (blocked four - blocked short)", "D", "B")):
            say(f"   {nm}: {con(rows, g(a, b), keep)['mean']:+.2f}")
        nl = [d for d in rows if keep(d) and "nlong_random" in d]
        for k in ("nlong_blocked", "nlong_random"):
            Dd = defaultdict(list)
            for d in nl:
                Dd[d["dataset"]].append(d[k])
            say(f"   {k}: {np.mean([np.mean(v) for v in Dd.values()]):.2f} (datasets {len(Dd)})")
    say("NOTE regen_lokal.py cells: A = random OOF, 7 short; B = blocked OOF, 7 short; C = random OOF, 28; D = blocked OOF, 28.")
    say("\n# 4. Committee composition (headline set, seed 20118)")
    Dd = defaultdict(list); slot = defaultdict(Counter)
    for d in rows:
        if H(d):
            m = d["members"].split("+"); lr = [k.split("_", 1)[1] for k in m]
            Dd[d["dataset"]].append((len({FAMILY[x] for x in lr}), len(set(lr)), len({k.split("_", 1)[0] for k in m})))
            slot[d["dataset"]].update(lr)
    arr = np.array([np.mean(v, axis=0) for v in Dd.values()]); say("families, configurations, scales per committee:", np.round(arr.mean(0), 2))
    share = {l: np.mean([slot[ds][l] / sum(slot[ds].values()) for ds in slot]) for l in L}; say("slot shares (dataset-weighted):", {l: round(100 * v, 1) for l, v in share.items()})
    for l in L:
        say(f"   removal of {l}: drop {fmt(con(rows, lambda d, l=l: d['main'] - d[f'drop:{l}'], H), ci=False)}")
    say("\n# 5. Gain against comparator F1 (headline set)")
    for b in ("ag_tpf", "ag_short", "ag_grp"):
        Dg, Df = defaultdict(list), defaultdict(list)
        for d in rows:
            if H(d) and d[b] is not None:
                Dg[d["dataset"]].append(d["main"] - d[b]); Df[d["dataset"]].append(d[b])
        gm = {k: np.mean(v) for k, v in Dg.items()}; fm = {k: np.mean(v) for k, v in Df.items()}
        lo = [gm[k] for k in gm if fm[k] < 70]; hi = [gm[k] for k in gm if fm[k] >= 85]; rho = spearmanr([fm[k] for k in gm], [gm[k] for k in gm])
        tl = {pn: np.mean([d["main"] - d[b] for d in rows if H(d) and P[pn](d) and d[b] is not None]) for pn in ("unit", "time")}
        say(f"{b}: F1<70 n={len(lo)} {np.mean(lo):+.2f}; F1>=85 n={len(hi)} {np.mean(hi):+.2f}; Spearman {rho.statistic:+.2f} p={rho.pvalue:.3f}; task-level unit {tl['unit']:+.2f} time {tl['time']:+.2f}")
    say("\n# 6. Datasets with a negative gain vs AutoGluon+TabPFN-3")
    for lab, keep in (("headline", H), ("5-9", lambda d: d["round"] == "s59")):
        Dg = defaultdict(list)
        for d in rows:
            if keep(d):
                Dg[d["dataset"]].append(d["main"] - d["ag_tpf"])
        say(lab, {k: round(float(np.mean(v)), 2) for k, v in sorted(Dg.items(), key=lambda kv: np.mean(kv[1])) if np.mean(v) < 0})
    Dg = defaultdict(list)
    for d in rows:
        if H(d):
            Dg[d["dataset"]].append(d["main"] - d["ag_tpf"])
    top = sorted(((k, float(np.mean(v))) for k, v in Dg.items()), key=lambda kv: -kv[1])[:3]; say("largest gains:", [(k, round(v, 2)) for k, v in top])
    say("AG bagged without UNSW:", fmt(con(rows, g("main", "ag_grp"), lambda d: H(d) and d["dataset"] != "unsw")))
    say("\n# 7. Fusion")
    for lab, keep in (("pooled 34", H), ("confirmation without excluded", lambda d: d["round"] == "f4" and d["dataset"] != "dsadc")):
        for pn in ("all", "unit", "time"):
            s = con(rows, g("main", "v2_tpf"), lambda d: keep(d) and P[pn](d))
            if s:
                say(f"{lab:30s} {pn:4s} {fmt(s)}")
    say("pooled without 13 unverified:", fmt(con(rows, g("main", "v2_tpf"), lambda d: H(d) and not (d["round"] == "29" and d["task"] in UNVERIFIED))))
    Dg = defaultdict(list)
    for d in rows:
        if d["round"] == "f4" and d["dataset"] != "dsadc" and d["v2_tpf"] is not None:
            Dg[d["dataset"]].append(d["main"] - d["v2_tpf"])
    say("confirmation per dataset (main - fusion):", {k: round(float(np.mean(v)), 2) for k, v in Dg.items()})
    say("\n# 8. Holm within families (headline set, unadjusted p from the Wilcoxon test)")
    for fam, bs in (("comparators", ("ag_tpf", "ag_short", "ag_grp", "v2_tpf")), ("controls", ("fixed", "selected", "S1", "S2"))):
        ss = [con(rows, g("main", b), H) for b in bs]; adj = holm(np.array([s["p"] for s in ss]))
        for b, s, a in zip(bs, ss, adj):
            say(f"   {fam:11s} main-{b:8s} p={s['p']:.2e} Holm={a:.2e}")

    # ---------------- deep, seed and tuned (eval_lokal) ----------------
    S = list(csv.DictReader(open(EV / "seed_per_task.csv"))); by = defaultdict(dict)
    for r in S:
        by[r["task"]][int(r["seed_base"])] = r
    SEEDS = (20118, 31337, 42421); tasks = sorted(by); dsn = {t: by[t][20118]["dataset"] for t in tasks}; prot = {t: by[t][20118]["protocol"] for t in tasks}
    say("\n# 9. Seeds")
    same = 0; shared = []; sds = []
    for t in tasks:
        cm = [set(by[t][s]["committee"].split("+")) for s in SEEDS]; same += cm[0] == cm[1] == cm[2]
        shared += [len(a & b) for a, b in itertools.combinations(cm, 2)]; sds.append(np.std([float(by[t][s]["f1"]) for s in SEEDS], ddof=1))
    say(f"tasks {len(tasks)}; identical committee over 3 seeds: {same}; shared members per seed pair: {np.mean(shared):.2f}; per-task SD mean {np.mean(sds):.2f} median {np.median(sds):.2f}")
    per_seed = []
    for s in SEEDS:
        Dd = defaultdict(list)
        for t in tasks:
            Dd[dsn[t]].append(float(by[t][s]["f1"]) - float(by[t][s]["comparator_f1"]))
        per_seed.append(np.mean([np.mean(v) for v in Dd.values()]))
    say(f"SD of the main contrast over seeds: {np.std(per_seed, ddof=1):.3f}")
    deep = defaultdict(dict); oof = defaultdict(dict)
    for f in ("deep_per_task.csv", "deep_rnn_per_task.csv"):
        for r in csv.DictReader(open(EV / f)):
            p = "rnn_selected" if (f.startswith("deep_rnn") and r["predictor"] == "dl_selected") else r["predictor"]  # as analisis_rnn.py
            deep[p][(r["task"], int(r["seed_base"]))] = float(r["test_f1"]); oof[p][(r["task"], int(r["seed_base"]))] = float(r["oof_f1"])
    say("\n# 10. Deep")
    base = {k: v for k, v in deep.items() if "|" in k}
    sel30 = {}
    for t in tasks:
        for s in SEEDS:
            best = max(base, key=lambda p: (oof[p].get((t, s), -1), p)); sel30[(t, s)] = deep[best][(t, s)]
    sets = {"dl_selected": deep["dl_selected"], "rnn_selected": deep["rnn_selected"], "all30_selected": sel30}
    for arch in ("lstm", "gru", "bilstm", "bigru", "transformer"):
        v = {inp: con([dict(dataset=dsn[t], v=np.mean([float(by[t][s]["f1"]) - deep[f"{arch}|{inp}"][(t, s)] for s in SEEDS])) for t in tasks], lambda d: d["v"])["mean"] for inp in ("raw_short", "raw_long", "hybrid")}
        say(f"{arch:11s} raw_short {v['raw_short']:+.2f} raw_long {v['raw_long']:+.2f} hybrid {v['hybrid']:+.2f} narrowing (raw_short - hybrid) {v['raw_short'] - v['hybrid']:+.2f}")
    for nm, dp in [("lstm|hybrid", deep["lstm|hybrid"]), ("gru|hybrid", deep["gru|hybrid"])] + list(sets.items()):
        rr = [dict(dataset=dsn[t], protocol=prot[t], t=t, v=np.mean([float(by[t][s]["f1"]) - dp[(t, s)] for s in SEEDS]),
                   ag=np.mean([dp[(t, s)] - float(by[t][s]["comparator_f1"]) for s in SEEDS]), f=np.mean([dp[(t, s)] for s in SEEDS])) for t in tasks]
        s1 = con(rr, lambda d: d["v"]); s2 = con(rr, lambda d: d["ag"])
        Dg, Df = defaultdict(list), defaultdict(list)
        for d in rr:
            Dg[d["dataset"]].append(d["v"]); Df[d["dataset"]].append(d["f"])
        gm = {k: np.mean(v) for k, v in Dg.items()}; fm = {k: np.mean(v) for k, v in Df.items()}; rho = spearmanr([fm[k] for k in gm], [gm[k] for k in gm])
        lo = [gm[k] for k in gm if fm[k] < 70]; hi = [gm[k] for k in gm if fm[k] >= 85]
        lead = {k: round(-v, 2) for k, v in gm.items() if v < 0}
        tl = {pn: np.mean([d["v"] for d in rr if d["protocol"] == pn]) for pn in ("unit", "time")}
        say(f"{nm:16s} HiCLE-deep {fmt(s1)} | deep-AG {s2['mean']:+.2f} pos {s2['pos']}/{s2['n']} | F1<70 n={len(lo)} {np.mean(lo):+.2f} F1>=85 n={len(hi)} {np.mean(hi):+.2f} rho {rho.statistic:+.2f} p={rho.pvalue:.3f} | task unit {tl['unit']:+.2f} time {tl['time']:+.2f} | deep leads {lead}")
    for d_ in ("stdbc", "roomc"):
        ts = [t for t in tasks if dsn[t] == d_]
        hm = np.mean([float(by[t][s]["f1"]) for t in ts for s in SEEDS])
        say(f"{d_}: HiCLE {hm:.1f}; " + "; ".join(f"{p} {np.mean([deep[p][(t, s)] for t in ts for s in SEEDS]):.1f}" for p in ("lstm|hybrid", "gru|hybrid", "dl_selected")))
    say("\n# 11. Tuned")
    T = {r["task"]: r for r in csv.DictReader(open(EV / "tuned_per_task.csv"))}
    ch = sum(set(T[t]["committee"].split("+")) != set(by[t][20118]["committee"].split("+")) for t in T)
    say(f"tuned tasks {len(T)}; committee differs from fixed on {ch}")
    rat = [float(T[t]["fit_s"]) / float(by[t][20118]["fit_s"]) for t in T if T[t].get("fit_s") and by[t][20118].get("fit_s")]
    say(f"fit-time ratio tuned/fixed over {len(rat)} tasks (hosts not matched): median {np.median(rat):.1f}")
    (OUT / "rinci.txt").write_text("\n".join(lines) + "\n")
