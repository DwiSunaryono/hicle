"""Path B evaluator: reads the closed deep prediction files, then the TEST labels of each task from its asset, and
writes one row per task, seed and scored predictor: the six architecture x input configurations with the learning rate
chosen on TRAIN, and the DL-selected configuration (best of 12 by pooled OOF F1). TRAIN-side choices only.
Usage: python eval_deep.py <tasks.csv> <deep prediction folder> <output csv>"""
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
            chosen = {g: sorted([k for k in cfg if "|".join(k.split("|")[:2]) == g], key=lambda k: (-oof[k], float(k.split("|")[2])))[0] for g in chosen}
        best = sorted(cfg, key=lambda k: (-oof[k], cfg.index(k)))[0]
        E = json.loads(str(z["refit_epochs"])); B = json.loads(str(z["best_epochs"])); NP = json.loads(str(z["n_parameters"])); S = json.loads(str(z["seconds"]))
        v = json.loads(str(z["versions"])); h = hashlib.sha256(f.read_bytes()).hexdigest()[:16]
        for name, k in [*chosen.items(), ("dl_selected", best)]:
            P = z["test_proba"][cfg.index(k)]; arch, inp, lr = k.split("|")
            rows.append(dict(task=task, dataset=t["dataset"], protocol=t["protocol"], seed_base=int(z["seed_base"]), seed_actual=int(z["seed_actual"]),
                             predictor=name, arch=arch, input_variant=inp, lr=float(lr), best_epochs=" ".join(map(str, B[k])), refit_epochs=E[k],
                             oof_f1=oof[k], test_f1=f1(yte, c[P.argmax(1)], len(c)), n_parameters=NP[k], fit_predict_s=S[k],
                             features_s=S["features"], device=v["device"], gpu=v["gpu"], host=v["host"], file_sha16=h))
    with open(sys.argv[3], "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(len(rows), "rows written")
