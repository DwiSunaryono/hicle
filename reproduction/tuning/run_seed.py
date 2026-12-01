"""Path A runner: the main version of HiCLE for one task and one seed base, with the hicle package.

For the task the runner refits everything that depends on the seed: out-of-fold predictions of all 28 candidates on
the inner folds of the main version (unit groups, or forward time blocks with per-fold statistics and the horizon gap),
the ranking by pooled out-of-fold F1, the top-5 committee, and the full-TRAIN refit of the committee. It checks that
the inner folds equal the archived folds of the task. TEST labels are not read: the runner writes TEST class
probabilities only, and eval_seed.py scores them later.

Output <out>/<task>__seed<base>.npz (written atomically): test_proba, classes, test_index, members, oof (28 x rows x
classes), val_mask, candidates, oof_f1, timing, versions. Usage:
  HICLE_SRC=<hicle/src> python run_seed.py <tasks.csv> <task_id> <seed_base> <out> [n_jobs]"""
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, os.environ.get("HICLE_SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src")))
import numpy as np  # noqa: E402

import hicle  # noqa: E402
from hicle import HiCLE  # noqa: E402
from hicle.model import time_blocks, unit_folds  # noqa: E402


def local(path, root_map):
    """Map a path of the central machine to this host (HICLE_PATHMAP='old=>new;old=>new')."""
    for old, new in root_map:
        if path.startswith(old):
            return new + path[len(old):]
    return path


if __name__ == "__main__":
    tasks_csv, task_id, base, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]); n_jobs = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    pm = [tuple(x.split("=>")) for x in os.environ.get("HICLE_PATHMAP", "").split(";") if "=>" in x]
    row = next(r for r in csv.DictReader(open(tasks_csv)) if r["task_id"] == task_id)
    dst = out / f"{task_id}__seed{base}.npz"
    if dst.exists():
        sys.exit(0)
    p = np.load(local(row["panel"], pm), allow_pickle=True); a = np.load(local(row["asset"], pm))
    tr, te, ref = a["train"], a["test"], a["reference"]; kappa = int(row["kappa"]); seed = base + kappa
    arch = np.load(Path(local(row["work"], pm)) / "folds" / f"{task_id}.npz")["fold"]
    mine = unit_folds(p["unit"][tr]) if row["protocol"] == "unit" else time_blocks(p["time"][tr])
    assert np.array_equal(arch, mine), f"{task_id}: inner folds differ from the archived folds"
    assert np.array_equal(p["y"][tr], a["y_train"]), f"{task_id}: TRAIN labels differ from the asset"
    t0 = time.perf_counter()
    m = HiCLE(protocol="unit" if row["protocol"] == "unit" else "time", horizon=int(row["horizon"]), seed=seed, n_jobs=n_jobs)
    m.fit(p["X"], p["y"], p["unit"], p["order"], tr, G=p["G"], time=p["time"], reference_rows=ref)
    t_fit = time.perf_counter() - t0
    P = m.predict_proba(p["X"], p["unit"], p["order"], te, G=p["G"], time=p["time"]); t_pred = time.perf_counter() - t0 - t_fit
    assert np.isfinite(P).all() and np.allclose(P.sum(1), 1, atol=1e-6)
    out.mkdir(parents=True, exist_ok=True); tmp = out / f".{task_id}__seed{base}.{os.getpid()}.npz"
    import numba, pandas, sklearn, lightgbm  # noqa: E401
    np.savez_compressed(tmp, test_proba=P.astype(np.float32), classes=m.classes_, test_index=te, members=np.array(m.report_.members), candidates=np.array(m.candidates),
                        oof=np.stack([m._oof[k] for k in m.candidates]).astype(np.float32), val_mask=m._val, oof_f1=json.dumps(m.report_.oof_f1),
                        seed_base=base, seed_actual=seed, timing=json.dumps(dict(fit_s=t_fit, predict_s=t_pred, **m.report_.seconds)),
                        versions=json.dumps(dict(hicle=hicle.__version__, numpy=np.__version__, pandas=pandas.__version__, sklearn=sklearn.__version__, lightgbm=lightgbm.__version__, numba=numba.__version__, host=platform.node())))
    os.replace(tmp, dst)
    print(task_id, base, "members", m.report_.members, f"{t_fit:.0f}s", flush=True)
