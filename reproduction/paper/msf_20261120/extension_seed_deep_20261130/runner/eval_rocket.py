"""Path C evaluator (fold-local MiniRocket): reads the closed MiniRocket prediction files, then the TEST labels of each
task from its asset, and writes one row per task and scored predictor: each input with the class weighting chosen on
TRAIN, and the MiniRocket-selected configuration (best of all configurations by pooled OOF F1). TRAIN-side choices only.
Usage: python eval_rocket.py <tasks.csv> <prediction folder> <output csv>"""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

from eval_seed import f1

if __name__ == "__main__":
    tasks = {r["task_id"]: r for r in csv.DictReader(open(sys.argv[1]))}; rows = []
    for f in sorted(Path(sys.argv[2]).glob("*__seed*.npz")):
        z = np.load(f); task = f.name.split("__seed")[0]; t = tasks[task]; a = np.load(Path(__file__).resolve().parents[2] / t["asset"])
        assert np.array_equal(z["test_index"], a["test"]), f"{task}: TEST index mismatch"
        c = z["classes"]; yte = a["y_test"].astype(int); cfg = list(z["configs"]); oof = json.loads(str(z["oof_f1"]))
        chosen = json.loads(str(z["chosen"]))
        if os.environ.get("HICLE_METRIK") == "macro":  # choices again on pooled OOF macro-F1, with the run's tie rules
            ytr = a["y_train"].astype(int); v = z["val_mask"]
            oof = {k: f1(ytr[v], c[z["oof"][i][v].argmax(1)], len(c)) for i, k in enumerate(cfg)}
            chosen = {g: sorted([k for k in cfg if "|".join(k.split("|")[:2]) == g], key=lambda k: (-oof[k], ("none", "balanced").index(k.split("|")[2])))[0] for g in chosen}
        best = sorted(cfg, key=lambda k: (-oof[k], cfg.index(k)))[0]
        S = json.loads(str(z["seconds"])); v = json.loads(str(z["versions"])); h = hashlib.sha256(f.read_bytes()).hexdigest()[:16]
        for name, k in [*chosen.items(), ("minirocket_selected", best)]:
            P = z["test_proba"][cfg.index(k)]; tf, inp, w = k.split("|")
            rows.append(dict(task=task, dataset=t["dataset"], protocol=t["protocol"], seed_base=int(z["seed_base"]), seed_actual=int(z["seed_actual"]),
                             predictor=name, transform=tf, input_variant=inp, class_weight=w, oof_f1=oof[k],
                             test_f1=f1(yte, c[P.argmax(1)], len(c)), fit_predict_s=S[k], features_s=S["features"],
                             host=v["host"], aeon=v["aeon"], file_sha16=h))
    with open(sys.argv[3], "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(len(rows), "rows written")
