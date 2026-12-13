"""Path A evaluator: reads the closed prediction files of run_seed.py, then the TEST labels of each task from its asset,
and writes eval/seed_per_task.csv (task, dataset, protocol, seed_base, seed_actual, F1, comparator F1, delta,
committee). The comparator is the frozen AutoGluon + TabPFN-3 prediction of the main analysis (not reseeded).
Usage: python eval_seed.py <tasks.csv> <prediction folder> <output csv>"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

X = Path(str(Path(__file__).resolve().parents[2]) + "")


def f1(y, pred, n):
    if os.environ.get("HICLE_METRIK") == "macro":  # DAJ metric standardization (see analisis_msf.f1)
        return 100 * f1_score(y, pred, average="macro")
    return 100 * f1_score(y, pred, average="macro" if n == 2 else "weighted")


if __name__ == "__main__":
    tasks = {r["task_id"]: r for r in csv.DictReader(open(sys.argv[1]))}; pred_dir = Path(sys.argv[2])
    comp = {(r["round"], r["task"]): r for r in csv.DictReader(open(X / "versi_utama/per_task.csv"))}
    rows = []
    for f in sorted(pred_dir.glob("*__seed*.npz")):
        z = np.load(f); task = f.name.split("__seed")[0]; t = tasks[task]; a = np.load(Path(__file__).resolve().parents[2] / t["asset"])
        assert np.array_equal(z["test_index"], a["test"]), f"{task}: TEST index mismatch"
        c = z["classes"]; yte = a["y_test"].astype(int); s = f1(yte, c[z["test_proba"].argmax(1)], len(c))
        ag = float(comp[(t["round"], task)]["ag_tpf"]) if comp[(t["round"], task)]["ag_tpf"] else np.nan
        rows.append(dict(task=task, dataset=t["dataset"], protocol=t["protocol"], round=t["round"], seed_base=int(z["seed_base"]), seed_actual=int(z["seed_actual"]),
                         f1=s, comparator_f1=ag, delta=s - ag, committee="+".join(z["members"].tolist()), archived_main_f1=float(t["archived_main_f1"]),
                         fit_s=json.loads(str(z["timing"]))["fit_s"]))
    with open(sys.argv[3], "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(len(rows), "task-seed rows written")
