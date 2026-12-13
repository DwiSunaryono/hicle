"""Mechanism audit of HiCLE on stored predictions only (no fit), corrected main version (R5 + fold-local).
Per task of the headline set (167 tasks, 34 datasets): TEST and OOF F1 of the 28 candidates, OOF-TEST rank agreement,
selection regret of the single pick and of the committee against the best candidate on TEST (oracle, for diagnosis
only), committee gain over its mean and best member, error diversity of members (pairwise disagreement and error
correlation on TEST rows), scales in the committee; for new-unit tasks with random-fold OOF, the same agreement and
regret under random folds; an information-matched comparison of tabular learners on short-context features with deep
networks given 20 previous rows plus the same features; the multi-scale fusion against AutoGluon; and for the tuned
unit tasks, OOF change against TEST change. Aggregation: task -> dataset mean -> mean over datasets; bootstrap over
datasets, 5000 draws, seed 20261120. Output regen_lokal/mekanisme_per_task.csv and regen_lokal/mekanisme.txt.
Usage: python mekanisme.py"""
import csv
import itertools
import os
from collections import defaultdict

os.environ["MODE"] = "lokal"
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import regen_lokal as RL  # noqa: E402

R = RL.R; OUT = R / os.environ.get("HICLE_REGEN", "regen_lokal"); EV = R / "extension_seed_deep_20261130" / os.environ.get("HICLE_EVAL", "eval_lokal"); TU = R / "extension_seed_deep_20261130" / "results" / "tuned_lokal"
ALL = RL.ALL; lines = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); lines.append(s)


def dsum(rows, key, keep=lambda d: True):
    D = defaultdict(list)
    for d in rows:
        if keep(d) and d.get(key) is not None and np.isfinite(d[key]):
            D[d["dataset"]].append(d[key])
    x = np.array([np.mean(v) for v in D.values()]); lo, hi = RL.boot(x)
    return f"{x.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] median {np.median(x):+.2f} pos {(x > 0).sum()}/{len(x)}"


def single(T, k, yte, c):
    return RL.committee_f1(T, [k], yte, c)


if __name__ == "__main__":
    main = [r for r in csv.DictReader(open(OUT / "per_task.csv")) if r["round"] in ("29", "f4") and r["dataset"] != "dsadc"]
    rows = []
    for r in main:
        rnd, t = r["round"], r["task"]; sname = next(s for s in RL.WORK if (RL.work(s, rnd) / "zoo" / t).is_dir()); W = RL.work(sname, rnd)
        Zt = {k: np.load(W / "zoo" / t / f"{k}.npz") for k in ALL}; z0 = Zt[ALL[0]]; y, c, yte = z0["y_train"], z0["classes"], z0["y_test"]
        if r["protocol"] == "time":
            Zo = {k: np.load(W / "zoo_maju" / t / f"{k}.npz") for k in ALL}; mask = Zo[ALL[0]]["val"]
        else:
            Zo = {k: np.load(W / "zoo_lokal" / t / f"{k}.npz") for k in ALL}; mask = None
        T = {k: Zt[k]["test"] for k in ALL}
        o, fo = RL.order(y, Zo, c, mask=mask); te = {k: single(T, k, yte, c) for k in ALL}; mem = o[:5]
        oracle = max(te.values()); comm = RL.committee_f1(T, mem, yte, c)
        pred = {k: c[T[k].argmax(1)] for k in mem}; err = {k: (pred[k] != yte).astype(float) for k in mem}
        dis, ecor = [], []
        for a, b in itertools.combinations(mem, 2):
            dis.append(np.mean(pred[a] != pred[b]))
            if err[a].std() > 0 and err[b].std() > 0:
                ecor.append(np.corrcoef(err[a], err[b])[0, 1])
        cross = [(a, b) for a, b in itertools.combinations(ALL, 2)]
        d = dict(round=rnd, task=t, dataset=r["dataset"], protocol=r["protocol"], main=comm, selected=te[o[0]], oracle=oracle,
                 regret_single=oracle - te[o[0]], regret_comm=oracle - comm, comm_minus_mean=comm - np.mean([te[k] for k in mem]),
                 comm_minus_best=comm - max(te[k] for k in mem), rho_blocked=spearmanr([fo[k] for k in ALL], [te[k] for k in ALL]).statistic,
                 disagree=np.mean(dis), errcorr=np.mean(ecor) if ecor else np.nan, n_scales=len({k.split("_")[0] for k in mem}),
                 oof_gap_1_5=fo[o[0]] - fo[o[4]], test_sd_top5=np.std([te[k] for k in mem]),
                 top_scale=o[0].split("_")[0], short_hgb=te["short_hgb"])
        # error correlation: same learner across scales vs same scale across learners, among all 28 candidates
        P = {k: (c[T[k].argmax(1)] != yte).astype(float) for k in ALL}; sl, ss = [], []
        for a, b in cross:
            if P[a].std() == 0 or P[b].std() == 0:
                continue
            v = np.corrcoef(P[a], P[b])[0, 1]
            if a.split("_", 1)[1] == b.split("_", 1)[1]:
                sl.append(v)
            elif a.split("_")[0] == b.split("_")[0]:
                ss.append(v)
        d["errcorr_same_learner_cross_scale"] = np.mean(sl) if sl else np.nan; d["errcorr_same_scale_cross_learner"] = np.mean(ss) if ss else np.nan
        rs = W / "zoo_rnd_lokal" / t
        if r["protocol"] == "unit" and rs.is_dir() and len(list(rs.glob("*.npz"))) == 28:
            Zr = {k: np.load(rs / f"{k}.npz") for k in ALL}; orr, fr = RL.order(y, Zr, c)
            d.update(rho_random=spearmanr([fr[k] for k in ALL], [te[k] for k in ALL]).statistic, regret_single_random=oracle - te[orr[0]],
                     regret_comm_random=oracle - RL.committee_f1(T, orr[:5], yte, c), oof_optimism_random=np.mean([fr[k] for k in orr[:5]]) - np.mean([te[k] for k in orr[:5]]),
                     oof_optimism_blocked=np.mean([fo[k] for k in mem]) - np.mean([te[k] for k in mem]))
        rows.append(d)
    keys = list(dict.fromkeys(k for d in rows for k in d))
    with open(OUT / "mekanisme_per_task.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    P = {"all": lambda d: True, "unit": lambda d: d["protocol"] == "unit", "time": lambda d: d["protocol"] == "time"}

    say("# M4 committee vs imperfect selection (headline 34; oracle = best candidate on TEST, diagnosis only)")
    for k in ("regret_single", "regret_comm", "comm_minus_mean", "comm_minus_best"):
        say(f"{k:16s} " + " | ".join(f"{p} {dsum(rows, k, f)}" for p, f in P.items()))
    say("share of tasks where committee beats its best member:", round(np.mean([d["comm_minus_best"] > 1e-9 for d in rows]), 3),
        "| beats selected single:", round(np.mean([d["main"] > d["selected"] + 1e-9 for d in rows]), 3), "| ties:", round(np.mean([abs(d["main"] - d["selected"]) <= 1e-9 for d in rows]), 3))
    for p, f in P.items():
        rr = [d for d in rows if f(d)]
        say(f"{p}: mean pairwise disagreement {np.mean([d['disagree'] for d in rr]):.3f}; member error corr {np.nanmean([d['errcorr'] for d in rr]):.3f}; "
            f"error corr same learner/cross scale {np.nanmean([d['errcorr_same_learner_cross_scale'] for d in rr]):.3f} vs same scale/cross learner {np.nanmean([d['errcorr_same_scale_cross_learner'] for d in rr]):.3f}; "
            f"scales in committee {np.mean([d['n_scales'] for d in rr]):.2f}; OOF gap rank1-rank5 {np.mean([d['oof_gap_1_5'] for d in rr]):.2f}")
    # committee benefit vs selection reliability
    gain = np.array([d["main"] - d["selected"] for d in rows]); rho = np.array([d["rho_blocked"] for d in rows])
    ok = np.isfinite(rho); s = spearmanr(rho[ok], gain[ok]); say(f"task level: committee-minus-single vs OOF-TEST rank agreement: Spearman {s.statistic:+.2f} p={s.pvalue:.3g} (n={ok.sum()})")
    q = np.nanquantile(rho, [1 / 3, 2 / 3])
    for lab, m in (("low agreement", rho <= q[0]), ("mid", (rho > q[0]) & (rho <= q[1])), ("high agreement", rho > q[1])):
        say(f"   {lab:15s} tasks {m.sum():3d} rho {np.nanmean(rho[m]):+.2f} committee-single {gain[m].mean():+.2f} regret single {np.mean([rows[i]['regret_single'] for i in np.flatnonzero(m)]):.2f}")
    say("\n# M3 blocked vs random validation, new-unit tasks with both OOF sets")
    rr = [d for d in rows if "rho_random" in d]
    for k in ("rho_random", "rho_blocked", "regret_single_random", "regret_single", "regret_comm_random", "regret_comm", "oof_optimism_random", "oof_optimism_blocked"):
        say(f"{k:22s} {dsum(rr, k)}")
    say("tasks", len(rr), "datasets", len({d['dataset'] for d in rr}))
    say("\n# M2/M5 scale choice by protocol")
    for p in ("unit", "time"):
        cnt = defaultdict(int)
        for d in rows:
            if d["protocol"] == p:
                cnt[d["top_scale"]] += 1
        say(p, "top-ranked scale counts:", dict(cnt), "| rho OOF-TEST", round(np.nanmean([d["rho_blocked"] for d in rows if d["protocol"] == p]), 3))

    # M1 information-matched: tabular learners on short-context features vs deep on 20 rows + the same features (seed 20118)
    say("\n# M1 information-matched comparison (seed 20118, headline 167 tasks)")
    rinci = {r["task"]: r for r in csv.DictReader(open(OUT / "rinci_per_task.csv")) if r["round"] in ("29", "f4") and r["dataset"] != "dsadc"}
    deep = defaultdict(dict)
    for f in ("deep_per_task.csv", "deep_rnn_per_task.csv"):
        for r in csv.DictReader(open(EV / f)):
            if r["seed_base"] == "20118":
                deep[r["predictor"] if not (f.startswith("deep_rnn") and r["predictor"] == "dl_selected") else "rnn_selected"][r["task"]] = float(r["test_f1"])
    tab = {d["task"]: d for d in rows}
    for arch in ("lstm", "gru", "bilstm", "bigru", "transformer"):
        for lab, val in (("fixed short HGB", lambda t: tab[t]["short_hgb"]), ("short-pool committee (7 learners)", lambda t: float(rinci[t]["pool:short"]))):
            rr2 = [dict(dataset=tab[t]["dataset"], v=val(t) - deep[f"{arch}|hybrid"][t]) for t in tab if t in deep[f"{arch}|hybrid"]]
            say(f"{lab:34s} - {arch}+context: {dsum(rr2, 'v')}")
    say("\n# Fusion and multi-scale: fusion - AutoGluon+TabPFN-3 (headline)")
    pt = [r for r in csv.DictReader(open(OUT / "per_task.csv")) if r["round"] in ("29", "f4") and r["dataset"] != "dsadc" and r["v2_tpf"]]
    for p, f in P.items():
        rr2 = [dict(dataset=r["dataset"], protocol=r["protocol"], v=float(r["v2_tpf"]) - float(r["ag_tpf"])) for r in pt]
        say(f"fusion - AG+TPF {p}: {dsum(rr2, 'v', f)}")
    rr2 = [dict(dataset=r["dataset"], v=float(r["v2_tpf"]) - float(r["fixed"])) for r in pt]; say("fusion - fixed joint HGB:", dsum(rr2, "v"))
    say("\n# Tuning: OOF change vs TEST change, unit tasks (tuned_lokal)")
    tl = {r["task"]: r for r in csv.DictReader(open(EV / "tuned_per_task.csv"))}; sp = {r["task"]: r for r in csv.DictReader(open(EV / "seed_per_task.csv")) if r["seed_base"] == "20118"}
    out = []
    for f in sorted(TU.glob("*__seed20118.npz")):
        t = f.name.split("__")[0]; z = np.load(f, allow_pickle=True); cand = list(z["candidates"]); sname = next(s for s in ("dev", "con", "kts", "f2", "f3", "f4") if (RL.WORK[s] / "zoo_lokal" / t).is_dir())
        Zo = {k: np.load(RL.WORK[sname] / "zoo_lokal" / t / f"{k}.npz") for k in ALL}; y, c = Zo[ALL[0]]["y_train"], Zo[ALL[0]]["classes"]
        fo_t = {k: RL.score(y, z["oof"][i], c) for i, k in enumerate(cand)}; fo_f = {k: RL.score(y, Zo[k]["oof"], c) for k in ALL}
        tuned_set = [k for k in ALL if k.split("_", 1)[1] in ("hgb", "hgbw", "lgb", "lgbw")]
        top_t = sorted(fo_t.values(), reverse=True)[:5]; top_f = sorted(fo_f.values(), reverse=True)[:5]
        out.append(dict(dataset=tl[t]["dataset"], d_oof_cand=np.mean([fo_t[k] - fo_f[k] for k in tuned_set]), d_oof_top5=np.mean(top_t) - np.mean(top_f),
                        d_test=float(tl[t]["f1"]) - float(sp[t]["f1"])))
    for k in ("d_oof_cand", "d_oof_top5", "d_test"):
        say(f"{k:11s} {dsum(out, k)}")
    (OUT / "mekanisme.txt").write_text("\n".join(lines) + "\n")
