"""Cost-accuracy trade-off of HiCLE design variants on the 142 development tasks, from stored predictions and the
per-candidate timing of ukur_biaya.py (one host, AMD Ryzen 9 9950X). No new training.

Cost of a variant on a task = feature construction for the scales it uses (state and cross-channel always; catch22
when long or joint is in the pool; unit-normalized features when that scale is in the pool) + inner-fold fit and OOF
prediction of every candidate in the pool + final fit on TRAIN and TEST prediction of its K members. The published
rule (28 candidates, K=5) is costed the same way, i.e. as the hicle package runs it (the timing run also fitted all 28
candidates on TRAIN for the audit; that extra step is not part of the method).
Accuracy: macro-F1 difference to the published rule, averaged within a dataset, then over 29 datasets, 95% bootstrap.
Output ws/biaya_akurasi.txt, ws/biaya_akurasi.csv. Usage: HICLE_METRIK=macro python ws/biaya_akurasi.py"""
import csv
import glob
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("HICLE_METRIK", "macro"); os.environ.setdefault("MODE", "lokal"); os.environ.setdefault("HICLE_REGEN", "regen_macro")
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent))
import numpy as np  # noqa: E402
import regen_lokal as RL  # noqa: E402

S = ("short", "long", "joint", "shortu")
TIME = {}
for f in glob.glob(str(H.parent / "*/biaya/*.json")) + glob.glob(str(H.parent / "biaya/*.json")):
    r = json.load(open(f)); TIME[r["task"]] = r


def pool(scales=S, learners=RL.L):
    return [n for n in RL.ALL if n.split("_")[0] in scales and n.split("_", 1)[1] in learners]


V = {"published: 4 scales x 7 learners, K=5": (pool(), 5)}
for k in (1, 3, 7, 10, 28):
    V[f"4 scales x 7 learners, K={k}"] = (pool(), k)
for sub, lab in ((("short",), "short only"), (("short", "shortu"), "short + unit-normalized"),
                 (("short", "joint", "shortu"), "without long"), (("short", "long", "shortu"), "without joint"),
                 (("long", "joint", "shortu"), "without short"), (("short", "long", "joint"), "without unit-normalized"),
                 (("joint",), "joint only"), (("long",), "long only")):
    V[f"scales: {lab}, K=5"] = (pool(sub), 5)
V["learners: without logistic regression, K=5"] = (pool(learners=[l for l in RL.L if l != "lrw"]), 5)
V["learners: HGB and LightGBM only, K=5"] = (pool(learners=("hgb", "hgbw", "lgb", "lgbw")), 5)
V["learners: without HGB (both), K=5"] = (pool(learners=("lgb", "lgbw", "et", "rfw", "lrw")), 5)
V["learners: LightGBM, ET, RF, LR (4), short + unit-normalized, K=5"] = (pool(("short", "shortu"), ("lgbw", "et", "rfw", "lrw")), 5)


def cost(t, names, members):
    r = TIME[t]; pc = r["per_candidate"]; sc = {n.split("_")[0] for n in names}
    feat = r["feat_state_s"] + r["feat_c3_s"] + (r["feat_catch22_s"] if sc & {"long", "joint"} else 0) + (r["feat_unit_s"] if "shortu" in sc else 0)
    inner = sum(pc[n]["oof_fit"] + pc[n]["oof_predict"] for n in names) + r["c3_fold_s"]
    final = sum(pc[n]["refit"] + pc[n]["predict"] for n in members)
    return feat + inner + final


if __name__ == "__main__":
    base = [r for r in csv.DictReader(open(H.parent / "regen_macro" / "per_task.csv")) if r["round"] == "29"]
    rows = []
    for r in base:
        t, proto = r["task"], r["protocol"]
        sname = next(s for s in RL.WORK if (RL.work(s, "29") / "zoo" / t).is_dir()); W = RL.work(sname, "29")
        Zt = {k: np.load(W / "zoo" / t / f"{k}.npz") for k in RL.ALL}; z0 = Zt[RL.ALL[0]]; y, c, yte = z0["y_train"], z0["classes"], z0["y_test"]
        Zo = ({k: np.load(W / "zoo_maju" / t / f"{k}.npz") for k in RL.ALL} if proto == "time" else {k: np.load(W / "zoo_lokal" / t / f"{k}.npz") for k in RL.ALL})
        mask = Zo[RL.ALL[0]]["val"] if proto == "time" else None
        d = dict(task=t, dataset=r["dataset"], ag=float(r["ag_tpf"]))
        for v, (names, k) in V.items():
            o = RL.order(y, Zo, c, mask=mask, names=names)[0][:k]
            d[v + "|f1"] = RL.committee_f1({n: Zt[n]["test"] for n in names}, o, yte, c); d[v + "|s"] = cost(t, names, o)
        d["ag|s"] = json.load(open(H.parent / "biaya_induk/ag_biaya.json")) and None
        rows.append(d)
    A = {r["task"]: r["fit_seconds"] for r in json.load(open(H.parent / "biaya_induk/ag_biaya.json"))}
    out = ["variant | median s per task | median share of published | mean macro-F1 vs published [95% CI] | datasets lower"]
    pub = "published: 4 scales x 7 learners, K=5"
    res = []
    for v in list(V) + ["AutoGluon + TabPFN-3 (300 s budget)"]:
        by = defaultdict(list); secs = []; share = []
        for d in rows:
            f1 = d["ag"] if v.startswith("AutoGluon") else d[v + "|f1"]; s = A[d["task"]] if v.startswith("AutoGluon") else d[v + "|s"]
            by[d["dataset"]].append(f1 - d[pub + "|f1"]); secs.append(s); share.append(s / d[pub + "|s"])
        x = np.array([np.mean(a) for a in by.values()]); b = np.random.default_rng(1).choice(x, (10000, len(x))).mean(1)
        res.append((v, np.median(secs), np.median(share), x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5), (x < 0).sum(), len(x)))
        out.append(f"{v} | {np.median(secs):.0f} | {np.median(share):.2f} | {x.mean():+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}] | {(x < 0).sum()}/{len(x)}")
    comp = defaultdict(list)
    for d in rows:
        r = TIME[d["task"]]; pc = r["per_candidate"]
        comp["features: state + cross-channel"].append(r["feat_state_s"] + r["feat_c3_s"]); comp["features: catch22 (long, joint)"].append(r["feat_catch22_s"])
        comp["features: unit-normalized"].append(r["feat_unit_s"]); comp["inner folds: 28 candidates"].append(sum(pc[n]["oof_fit"] + pc[n]["oof_predict"] for n in RL.ALL))
        mem = d and RL.ALL  # placeholder replaced below
    out.append(""); out.append("published rule, components (median s per task over 142 tasks):")
    for k, v in comp.items():
        out.append(f"  {k}: {np.median(v):.1f}")
    print("\n".join(out)); (H / "biaya_akurasi.txt").write_text("\n".join(out) + "\n")
    with open(H / "biaya_akurasi.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["variant", "median_s", "median_share", "mean_df1", "lo", "hi", "lower", "n"]); w.writerows(res)
