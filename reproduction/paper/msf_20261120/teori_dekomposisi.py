"""Empirical terms of the opportunity-regret-aggregation decomposition (Section 3.2 and Appendix B of the article) from stored
predictions of the corrected main version (R5 + fold-local), no fit. Per task (dataset x outer split) and per nested pair of
candidate pools P0 c P1 under a validation regime:
  T(c)  TEST F1 of candidate c (full-TRAIN refit, fixed per-candidate TEST probabilities)
  V(c)  validation F1 of c (pooled OOF rows: blocked unit folds / forward blocks; random row folds for the random regime)
  e(c)  = V(c) - T(c)
  O_j   = max_{c in P_j} T(c)                    oracle (best single candidate on TEST; diagnosis only)
  s_j   = argmax_{c in P_j} V(c)                 selected single candidate (tie: fixed library order)
  R_j   = O_j - T(s_j)                           deployment selection regret
  K_j   = committee of the five highest V in P_j (HiCLE rule); B_j = T(K_j) - T(s_j)  aggregation benefit
  dT    = T(K_1) - T(K_0) = G - (R_1 - R_0) + (B_1 - B_0),  G = O_1 - O_0   (identity, checked numerically)
  range_e(P) = max e - min e;  bound check R_j <= e(s_j) - e(c*_j) <= range_e(P_j)
  M_V = V(s_1) - V(s_0) >= 0, M_T = T(s_1) - T(s_0) = M_V - [e(s_1) - e(s_0)]; reversal = s_1 != s_0 and M_T < 0
  cross-evaluated opportunity (sensitivity analysis, not an unbiased population oracle): TEST rows split in two halves (by unit for new-unit tasks, first/second half of the period for later-period
  tasks); the oracle is chosen on one half and scored on the other, averaged over both directions; reported beside the empirical G, which the exact decomposition keeps.
Pairs: short (7) c four scales (28); short+long+joint (21) c four scales; regimes: deployment-aligned (all tasks) and random
(new-unit tasks with random-fold OOF). Factorial check: candidate identities, TRAIN labels and the TEST probabilities used
for both regimes are the same arrays; the archived random-fold zoo (zoo_rnd) TEST probabilities are compared with zoo.
Output regen_lokal/teori_per_task.csv, regen_lokal/teori.txt. Usage: python teori_dekomposisi.py"""
import csv
import os
from collections import defaultdict

os.environ["MODE"] = "lokal"
import numpy as np  # noqa: E402
from scipy.stats import spearmanr, wilcoxon  # noqa: E402

import regen_lokal as RL  # noqa: E402

R = RL.R; OUT = R / os.environ.get("HICLE_REGEN", "regen_lokal"); ALL = RL.ALL; L = RL.L
POOL = {"short": [f"short_{l}" for l in L], "three": [k for k in ALL if not k.startswith("shortu_")], "four": ALL}
PAIRS = [("short", "four"), ("three", "four")]
lines = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); lines.append(s)


def f1(y, p, n):
    return RL.f1(y, p, n)


def terms(V, T, Tk, pool):
    """Selected single, oracle, regret, committee and their scores within one pool."""
    order = sorted(pool, key=lambda k: (-V[k], ALL.index(k))); s = order[0]; cstar = max(pool, key=lambda k: (T[k], -ALL.index(k)))
    K = order[:5]; e = {k: V[k] - T[k] for k in pool}
    return dict(s=s, cstar=cstar, O=T[cstar], Ts=T[s], R=T[cstar] - T[s], TK=Tk(K), B=Tk(K) - T[s], range_e=max(e.values()) - min(e.values()),
                pair_e=e[s] - e[cstar], rho=spearmanr([V[k] for k in pool], [T[k] for k in pool]).statistic, opt=np.mean([V[k] - T[k] for k in K]), Vs=V[s])


if __name__ == "__main__":
    base = [r for r in csv.DictReader(open(OUT / "per_task.csv"))]
    rows = []; fact_checks = defaultdict(int)
    for r in base:
        rnd, t = r["round"], r["task"]; sname = next(s for s in RL.WORK if (RL.work(s, rnd) / "zoo" / t).is_dir()); W = RL.work(sname, rnd)
        Zt = {k: np.load(W / "zoo" / t / f"{k}.npz") for k in ALL}; z0 = Zt[ALL[0]]; y, c, yte = z0["y_train"], z0["classes"], z0["y_test"]; n = len(c)
        if r["protocol"] == "time":
            Zo = {k: np.load(W / "zoo_maju" / t / f"{k}.npz") for k in ALL}; mask = Zo[ALL[0]]["val"]
        else:
            Zo = {k: np.load(W / "zoo_lokal" / t / f"{k}.npz") for k in ALL}; mask = slice(None)
        P = {k: Zt[k]["test"] for k in ALL}; pred = {k: c[P[k].argmax(1)] for k in ALL}
        T = {k: 100 * f1(yte, pred[k], n) / 100 for k in ALL}  # f1 already in percent
        Tk = lambda K: f1(yte, c[(sum(P[k] for k in K) / len(K)).argmax(1)], n)
        regimes = {"aligned": {k: RL.score(y[mask], Zo[k]["oof"][mask], c) for k in ALL}}
        rs = W / "zoo_rnd_lokal" / t
        if r["protocol"] == "unit" and rs.is_dir() and len(list(rs.glob("*.npz"))) == 28:
            Zr = {k: np.load(rs / f"{k}.npz") for k in ALL}
            assert all(np.array_equal(Zr[k]["y_train"], y) and np.array_equal(Zr[k]["classes"], c) for k in ALL), t
            fact_checks["identity_and_labels_ok"] += 1
            old = W / "zoo_rnd" / t / "joint_hgb.npz"
            if old.exists() and "test" in np.load(old).files:
                same = all(np.allclose(np.load(W / "zoo_rnd" / t / f"{k}.npz")["test"], P[k], atol=1e-6) for k in ALL); fact_checks["archived_rnd_test_equal" if same else "archived_rnd_test_differs"] += 1
            regimes["random"] = {k: RL.score(y, Zr[k]["oof"], c) for k in ALL}
        # cross-evaluated opportunity: split of TEST rows
        aa = np.load(next((W / "assets").glob(f"{t}.*.npz")))
        if r["protocol"] == "unit":
            uu = np.unique(aa["unit_test"]); perm = np.random.default_rng(20261206).permutation(uu); half = np.isin(aa["unit_test"], perm[: len(uu) // 2])
        else:
            half = np.arange(len(yte)) < len(yte) // 2
        Th = {}
        for h, m_ in (("A", half), ("B", ~half)):
            Th[h] = {k: f1(yte[m_], pred[k][m_], n) for k in ALL} if m_.sum() > 0 and (~m_).sum() > 0 else None
        for reg, V in regimes.items():
            tt = {p: terms(V, T, Tk, POOL[p]) for p in POOL}
            for p0, p1 in PAIRS:
                a, b = tt[p0], tt[p1]; G = b["O"] - a["O"]; dT = b["TK"] - a["TK"]
                assert abs(dT - (G - (b["R"] - a["R"]) + (b["B"] - a["B"]))) < 1e-9
                assert b["R"] <= b["pair_e"] + 1e-9 <= b["range_e"] + 2e-9 and a["R"] <= a["pair_e"] + 1e-9 <= a["range_e"] + 2e-9
                MV, MT = b["Vs"] - a["Vs"], b["Ts"] - a["Ts"]
                hon = np.nan
                if Th["A"] is not None:
                    g = []
                    for h1, h2 in (("A", "B"), ("B", "A")):
                        o1 = max(POOL[p1], key=lambda k: Th[h1][k]); o0 = max(POOL[p0], key=lambda k: Th[h1][k]); g.append(Th[h2][o1] - Th[h2][o0])
                    hon = float(np.mean(g))
                rows.append(dict(round=rnd, task=t, dataset=r["dataset"], protocol=r["protocol"], regime=reg, pair=f"{p0}->{p1}", dT=dT, G=G, G_cx=hon,
                                 R0=a["R"], R1=b["R"], dR=b["R"] - a["R"], B0=a["B"], B1=b["B"], dB=b["B"] - a["B"], range_e0=a["range_e"], range_e1=b["range_e"],
                                 pair_e1=b["pair_e"], rho0=a["rho"], rho1=b["rho"], opt0=a["opt"], opt1=b["opt"], MV=MV, MT=MT, changed=int(b["s"] != a["s"]),
                                 reversal=int(b["s"] != a["s"] and MT < -1e-9), sufficient=int(G + a["R"] > b["range_e"]), single_gain=MT, comm_loss1=int(b["B"] < -1e-9)))
    keys = list(rows[0]); w = csv.DictWriter(open(OUT / "teori_per_task.csv", "w", newline=""), fieldnames=keys); w.writeheader(); w.writerows(rows)

    def ds(sel, key):
        D = defaultdict(list)
        for d in sel:
            if np.isfinite(d[key]):
                D[d["dataset"]].append(d[key])
        x = np.array([np.mean(v) for v in D.values()]); lo, hi = RL.boot(x)
        return x, f"{x.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] pos {(x > 0).sum()}/{len(x)}"

    H = lambda d: d["round"] in ("29", "f4") and d["dataset"] != "dsadc"
    say("# factorial checks:", dict(fact_checks))
    for reg in ("aligned", "random"):
        for pair in ("short->four", "three->four"):
            for prot in ("all", "unit", "time"):
                sel = [d for d in rows if H(d) and d["regime"] == reg and d["pair"] == pair and (prot == "all" or d["protocol"] == prot)]
                if not sel:
                    continue
                say(f"\n## {reg} | {pair} | {prot}: tasks {len(sel)}, datasets {len({d['dataset'] for d in sel})}")
                for k in ("dT", "G", "G_cx", "dR", "dB", "R0", "R1", "B0", "B1", "range_e1", "MV", "MT"):
                    say(f"   {k:9s} {ds(sel, k)[1]}")
                ch = [d for d in sel if d["changed"]]
                say(f"   selected single changes in {len(ch)}/{len(sel)} tasks; reversal (worse on TEST) {sum(d['reversal'] for d in sel)}/{len(ch)}; "
                    f"sufficient condition G+R0>range_e1 holds in {sum(d['sufficient'] for d in sel)}/{len(sel)}; committee below its selected single (B1<0) in {sum(d['comm_loss1'] for d in sel)}/{len(sel)}")
    # interaction decomposition (new units, both regimes; same G)
    say("\n# Interaction decomposition, short->four, new units: I = dT_blocked - dT_random = (dR_random - dR_blocked) + (dB_blocked - dB_random)")
    for lab, keep in (("0-4", lambda d: d["round"] in ("29", "f4") and d["dataset"] != "dsadc"), ("5-9", lambda d: d["round"] == "s59")):
        al = {d["task"]: d for d in rows if keep(d) and d["regime"] == "aligned" and d["pair"] == "short->four" and d["protocol"] == "unit"}
        ra = {d["task"]: d for d in rows if keep(d) and d["regime"] == "random" and d["pair"] == "short->four"}
        tk = [t for t in ra if t in al]; assert all(abs(al[t]["G"] - ra[t]["G"]) < 1e-12 for t in tk)
        comp = [dict(dataset=al[t]["dataset"], I=al[t]["dT"] - ra[t]["dT"], regret=ra[t]["dR"] - al[t]["dR"], aggregation=al[t]["dB"] - ra[t]["dB"]) for t in tk]
        for k in ("I", "regret", "aggregation"):
            x, s = ds(comp, k); say(f"   {lab} {k:11s} {s}")
        xr, _ = ds(comp, "regret"); xa, _ = ds(comp, "aggregation"); say(f"   {lab} share of I from the regret term: {xr.mean() / (xr.mean() + xa.mean()):.2f}; Wilcoxon regret term p={wilcoxon(xr).pvalue:.3g}, aggregation term p={wilcoxon(xa).pvalue:.3g}")
    # explanatory checks beyond the identity: dataset-level relations
    say("\n# Relations (aligned, short->four, headline; dataset means; Spearman)")
    sel = [d for d in rows if H(d) and d["regime"] == "aligned" and d["pair"] == "short->four"]
    D = defaultdict(lambda: defaultdict(list))
    for d in sel:
        for k in ("R1", "range_e1", "rho1", "opt1", "dT", "G_cx", "dR"):
            D[d["dataset"]][k].append(d[k])
    M = {k: np.array([np.nanmean(D[x][k]) for x in D]) for k in ("R1", "range_e1", "rho1", "opt1", "dT", "G_cx", "dR")}
    for a, b in (("range_e1", "R1"), ("rho1", "R1"), ("opt1", "R1"), ("G_cx", "dT"), ("dR", "dT")):
        s = spearmanr(M[a], M[b]); say(f"   {a} vs {b}: rho {s.statistic:+.2f} p={s.pvalue:.3g}")
    rr = [d for d in rows if d["regime"] == "random" and d["pair"] == "short->four"]; aa_ = {d["task"]: d for d in rows if d["regime"] == "aligned" and d["pair"] == "short->four"}
    say("   new units, random vs blocked, range_e of the four-scale pool:", ds(rr, "range_e1")[1], "vs", ds([aa_[d["task"]] for d in rr], "range_e1")[1])
    (OUT / "teori.txt").write_text("\n".join(lines) + "\n")
