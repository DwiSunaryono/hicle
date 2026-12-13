"""Builds eval_macro/ (DAJ metric standardization, 7 Dec 2026): the files of eval_lokal/ recomputed with macro-F1 for
selection and scoring (HICLE_METRIK=macro is set here). Unlike build_eval_lokal.py, no row is copied from the mixed-F1
evaluation:
  seed     unit tasks: committees from <work>/zoo_lokal (20118) or zoo_lokal_s<seed>; time tasks: 20118 from the main
           version (zoo_maju out-of-fold, zoo TEST), 31337 and 42421 from results/seed_semua (refit of all candidates)
  deep     eval_deep.py on results/all_deep (time) and deep_lokal_merged (unit); the same for the recurrent set
  tuned    results/tuned_refit_macro (committee chosen on out-of-fold macro-F1, members refitted)
  rocket   eval_rocket.py on results/rocket_lokal
Comparator: AutoGluon + TabPFN-3 from <regen>/per_task.csv (HICLE_REGEN, default regen_macro).
Usage: python build_eval_macro.py"""
import csv
import os
import subprocess
import sys
from pathlib import Path

os.environ["HICLE_METRIK"] = "macro"
import numpy as np  # noqa: E402

E = Path(__file__).resolve().parent.parent; R = E.parent; OUT = E / "eval_macro"; OUT.mkdir(exist_ok=True)
REG = R / os.environ.get("HICLE_REGEN", "regen_macro")
sys.path.insert(0, str(R))
from analisis_gabungan import f1  # noqa: E402
from msf_e import score  # noqa: E402

L = ("hgb", "hgbw", "lgb", "lgbw", "et", "rfw", "lrw"); ALL = [f"{s}_{l}" for s in ("short", "long", "joint", "shortu") for l in L]
STAGES = [R / s for s in (".", "con", "kts", "f2", "f3", "f4")]  # headline tasks (rounds 0-4 and confirmation)


def stage(t):
    return next(W for W in STAGES if (W / "zoo" / t).is_dir())


def top5(y, oof, c, mask=None):
    m = slice(None) if mask is None else mask
    fo = {k: score(y[m], oof[k][m], c) for k in ALL}; return sorted(ALL, key=lambda k: (-fo[k], ALL.index(k)))[:5]


def hicle(t, proto, seed):
    W = stage(t); Zt = {k: np.load(W / "zoo" / t / f"{k}.npz") for k in ALL}; z0 = Zt[ALL[0]]; c, yte = z0["classes"], z0["y_test"]
    if proto == "unit":
        src = W / ("zoo_lokal" if seed == 20118 else f"zoo_lokal_s{seed}")
        Zo = {k: np.load(src / t / f"{k}.npz") for k in ALL}; y = Zo[ALL[0]]["y_train"]
        sel = top5(y, {k: Zo[k]["oof"] for k in ALL}, c); T = {k: (Zt[k]["test"] if seed == 20118 else Zo[k]["test"]) for k in sel}
    elif seed == 20118:
        Zo = {k: np.load(W / "zoo_maju" / t / f"{k}.npz") for k in ALL}; y = z0["y_train"]
        sel = top5(y, {k: Zo[k]["oof"] for k in ALL}, c, Zo[ALL[0]]["val"]); T = {k: Zt[k]["test"] for k in sel}
    else:
        z = np.load(E / "results" / "seed_semua" / f"{t}__seed{seed}.npz"); cand = list(z["candidates"]); assert cand == ALL and np.array_equal(z["classes"], c)
        y = z0["y_train"]; v = z["val_mask"]
        sel = top5(y, {k: z["oof"][i] for i, k in enumerate(cand)}, c, v); T = {k: z["test_all"][cand.index(k)] for k in sel}
    P = sum(T.values()) / 5; return f1(yte, c[P.argmax(1)], len(c)), "+".join(sel)


def evaluate(script, folders, fn, keep):
    rows = []
    for d in folders:
        tmp = OUT / f"_{fn}_{d.name}"
        subprocess.run([sys.executable, str(E / "runner" / script), str(E / "tasks.csv"), str(d), str(tmp)], check=True, cwd=E / "runner", env=dict(os.environ))
        rows += [r for r in csv.DictReader(open(tmp)) if keep(d, r)]
    with open(OUT / fn, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(fn, len(rows), "rows")


if __name__ == "__main__":
    tasks = list(csv.DictReader(open(E / "tasks.csv")))
    comp = {r["task"]: r for r in csv.DictReader(open(REG / "per_task.csv")) if r["round"] in ("29", "f4")}
    rows = []
    for t in tasks:
        for s in (20118, 31337, 42421):
            v, com = hicle(t["task_id"], t["protocol"], s); ag = float(comp[t["task_id"]]["ag_tpf"])
            rows.append(dict(task=t["task_id"], dataset=t["dataset"], protocol=t["protocol"], round=t["round"], seed_base=s, seed_actual=s + int(t["kappa"]),
                             f1=v, comparator_f1=ag, delta=v - ag, committee=com))
    with open(OUT / "seed_per_task.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("seed_per_task.csv", len(rows), "rows")
    res = E / "results"; prot = {t["task_id"]: t["protocol"] for t in tasks}
    side = lambda d, r: (prot[r["task"]] == "time") == (d.name.startswith("all_"))  # noqa: E731
    evaluate("eval_deep.py", [res / "all_deep", res / "deep_lokal_merged"], "deep_per_task.csv", side)
    evaluate("eval_deep.py", [res / "all_deep_rnn", res / "deep_rnn_lokal_merged"], "deep_rnn_per_task.csv", side)
    evaluate("eval_rocket.py", [res / "rocket_lokal"], "rocket_per_task.csv", lambda d, r: True)
    tr = []
    for t in tasks:
        f = res / "tuned_refit_macro" / f"{t['task_id']}__seed20118.npz"
        if not f.exists():
            continue
        z = np.load(f); a = np.load(Path(__file__).resolve().parents[2] / t["asset"]); c = z["classes"]; yte = a["y_test"].astype(int); assert np.array_equal(z["test_index"], a["test"])
        v = f1(yte, c[z["test_proba"].argmax(1)], len(c)); ag = float(comp[t["task_id"]]["ag_tpf"])
        tr.append(dict(task=t["task_id"], dataset=t["dataset"], protocol=t["protocol"], round=t["round"], seed_base=20118, seed_actual=20118 + int(t["kappa"]),
                       f1=v, comparator_f1=ag, delta=v - ag, committee="+".join(z["members"].tolist()), retuned="+".join(z["retuned"].tolist())))
    with open(OUT / "tuned_per_task.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(tr[0])); w.writeheader(); w.writerows(tr)
    print("tuned_per_task.csv", len(tr), "rows")
