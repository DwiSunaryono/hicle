"""Path D runner: HiCLE with tuned boosting learners (Optuna), one task and one seed base per call.

Everything of the main version stays (four scales, seven learner families, features, outer inner folds, top-5 by
pooled OOF F1, full-TRAIN refit of the committee). The four boosting learners (HGB, class-weighted HGB, LightGBM,
class-weighted LightGBM) get hyperparameters tuned per scale; ExtraTrees, random forest and logistic regression keep
their fixed settings.

Nested validation: for every outer fold of HiCLE, a study tunes on the fold's fit rows only, with an inner scheme of
the same kind (three unit-group folds of the fit units, or two forward blocks of the fit rows with the horizon gap),
on the fold's feature matrix; the best setting is then fitted on the fold's fit rows and scores the held-out rows.
Pooled OOF F1 therefore never includes rows seen during tuning. For the refit, each boosting committee member is tuned
once more on all TRAIN rows with the outer folds as the inner scheme. TPE sampler (seed = learner seed), the fixed
setting enqueued as the first trial, 20 trials, MedianPruner after each inner fold, and a study stop after 8 trials
without improvement. TEST labels are not read.

Output <out>/<task>__seed<base>.npz as path A, plus tuned parameters and study counts. Usage:
  HICLE_SRC=<hicle/src> python run_tuned.py <tasks.csv> <task_id> <seed_base> <out> [n_jobs]"""
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, os.environ.get("HICLE_SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src")))
import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

import hicle  # noqa: E402
from hicle import HiCLE  # noqa: E402
from hicle.features import ContextFeatures  # noqa: E402
from hicle.learners import clean  # noqa: E402
from hicle.model import _job, f1, time_blocks, unit_folds  # noqa: E402
from run_seed import local  # noqa: E402

TUNED = ("hgb", "hgbw", "lgb", "lgbw"); N_TRIALS, PATIENCE = int(os.environ.get("N_TRIALS", 20)), 8  # N_TRIALS=1 runs only the fixed setting (check)


def model(name, seed, prm):
    import lightgbm as lgb
    from sklearn.ensemble import HistGradientBoostingClassifier
    cw = "balanced" if name.endswith("w") else None
    if name.startswith("hgb"):
        return HistGradientBoostingClassifier(early_stopping=False, class_weight=cw, random_state=seed, **prm)
    prm = {k: (0. if k.startswith("reg_") and v <= 1e-8 else v) for k, v in prm.items()}  # the lower end of the log range is the package default 0
    return lgb.LGBMClassifier(subsample_freq=1, class_weight=cw, n_jobs=1, verbose=-1, random_state=seed, **prm)


FIXED = {"hgb": dict(max_iter=150, max_leaf_nodes=15, learning_rate=.05, l2_regularization=1, min_samples_leaf=20),
         "lgb": dict(n_estimators=300, learning_rate=.05, num_leaves=31, subsample=.8, colsample_bytree=.8, min_child_samples=20, reg_lambda=1e-8, reg_alpha=1e-8)}


def space(trial, name):
    if name.startswith("hgb"):
        return dict(max_iter=trial.suggest_int("max_iter", 50, 500, log=True), max_leaf_nodes=trial.suggest_int("max_leaf_nodes", 7, 63, log=True),
                    learning_rate=trial.suggest_float("learning_rate", .01, .3, log=True), l2_regularization=trial.suggest_float("l2_regularization", 1e-3, 10, log=True),
                    min_samples_leaf=trial.suggest_int("min_samples_leaf", 5, 100, log=True))
    return dict(n_estimators=trial.suggest_int("n_estimators", 100, 800, log=True), num_leaves=trial.suggest_int("num_leaves", 7, 127, log=True),
                learning_rate=trial.suggest_float("learning_rate", .01, .3, log=True), subsample=trial.suggest_float("subsample", .5, 1.),
                colsample_bytree=trial.suggest_float("colsample_bytree", .5, 1.), min_child_samples=trial.suggest_int("min_child_samples", 5, 100, log=True),
                reg_lambda=trial.suggest_float("reg_lambda", 1e-8, 10, log=True), reg_alpha=trial.suggest_float("reg_alpha", 1e-8, 10, log=True))


def fitp(name, seed, prm, Xt, yt, Xq, classes):
    """Fit one tuned learner and return class probabilities on Xq aligned to classes, plus the fitted model."""
    Xt, Xq, empty = clean(np.array(Xt, copy=True), np.array(Xq, copy=True)); P = np.zeros((len(Xq), len(classes)))
    if len(np.unique(yt)) == 1:
        P[:, np.searchsorted(classes, yt[0])] = 1.
        return P, dict(model=None, single=yt[0], empty=empty)
    m = model(name, seed, prm).fit(Xt, yt); P[:, np.searchsorted(classes, m.classes_)] = m.predict_proba(Xq)
    return P, dict(model=m, single=None, empty=empty)


def tune(name, seed, splits, y, classes):
    """splits: list of (feature matrix, fit positions, validation positions). Returns best params and study counts."""
    import optuna
    from threadpoolctl import threadpool_limits
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed), pruner=optuna.pruners.MedianPruner(n_startup_trials=5))
    st.enqueue_trial(FIXED[name.rstrip("w")])
    best = {"v": -np.inf, "n": 0}

    def objective(trial):
        prm = space(trial, name); vals = []
        for i, (M, fi, va) in enumerate(splits):
            with threadpool_limits(1):
                P, _ = fitp(name, seed, prm, M[fi], y[fi], M[va], classes)
            vals.append(f1(y[va], classes[P.argmax(1)], len(classes))); trial.report(float(np.mean(vals)), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(vals))

    def stop(study, trial):
        if study.best_value > best["v"]:
            best["v"], best["n"] = study.best_value, 0
        else:
            best["n"] += 1
            if best["n"] >= PATIENCE:
                study.stop()
    t0 = time.perf_counter(); st.optimize(objective, n_trials=N_TRIALS, callbacks=[stop])
    states = [t.state.name for t in st.trials]
    return st.best_params, dict(trials=len(states), pruned=states.count("PRUNED"), best=st.best_value, seconds=time.perf_counter() - t0)


def inner_splits(M, fit, kind, unit_tr, tim_tr, hz):
    """Inner scheme on the fit positions of one outer fold, of the same kind as the outer scheme."""
    out = []
    if kind == "unit":
        g = unit_folds(unit_tr[fit])
        for k in np.unique(g):
            if (g != k).any():  # a fold with no fit unit is skipped (few units)
                out.append((M, fit[g != k], fit[g == k]))
    else:
        b = time_blocks(tim_tr[fit])
        for v in (1, 2):
            va = fit[b == v]
            fi = fit[(b < v) & (tim_tr[fit] + hz < tim_tr[va].min())] if len(va) else []
            if len(va) and len(fi):
                out.append((M, fi, va))
    return out


def tuned_job(name, seed, splits, Mfit, yfit, Mq, y, classes, key):
    if splits:
        params, info = tune(name, seed, splits, y, classes)
    else:  # no usable inner split: the fixed setting is kept and recorded as untuned
        params, info = dict(FIXED[name.rstrip("w")]), dict(trials=0, pruned=0, best=None, seconds=0.0, untuned=True)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        P, fitted = fitp(name, seed, params, Mfit, yfit, Mq, classes)
    return key, P, fitted, params, info


if __name__ == "__main__":
    tasks_csv, task_id, base, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]); NJ = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    pm = [tuple(x.split("=>")) for x in os.environ.get("HICLE_PATHMAP", "").split(";") if "=>" in x]
    row = next(r for r in csv.DictReader(open(tasks_csv)) if r["task_id"] == task_id)
    dst = out / f"{task_id}__seed{base}.npz"
    if dst.exists():
        sys.exit(0)
    p = np.load(local(row["panel"], pm), allow_pickle=True); a = np.load(local(row["asset"], pm))
    tr, te, ref = a["train"], a["test"], a["reference"]; seed = base + int(row["kappa"]); proto = row["protocol"]; hz = int(row["horizon"])
    arch = np.load(Path(local(row["work"], pm)) / "folds" / f"{task_id}.npz")["fold"]
    folds = unit_folds(p["unit"][tr]) if proto == "unit" else time_blocks(p["time"][tr])
    assert np.array_equal(arch, folds), f"{task_id}: inner folds differ from the archived folds"
    assert np.array_equal(p["y"][tr], a["y_train"]), f"{task_id}: TRAIN labels differ from the asset"
    t0 = time.perf_counter()
    m = HiCLE(protocol="unit" if proto == "unit" else "time", horizon=hz, seed=seed, n_jobs=NJ)
    X, G, unit, order, tim = m._panel(p["X"], p["G"], p["unit"], p["order"], p["time"])
    ytr = p["y"][tr].astype(int); classes = np.unique(ytr); n_raw = X.shape[1] + G.shape[1]
    m.features_ = ContextFeatures().fit(X, unit, order, tr, ref); m.n_raw_ = n_raw; m.classes_ = classes
    c3_all = m.features_.c3(X, G, unit, order); parts = m.features_.panel_parts(X, G, unit, order)
    catch_tr = m.features_.catch22(X, unit, order, tr); full = m._scale_rows(c3_all, catch_tr, parts, tr, n_raw)
    outer = []  # (scale matrices of the fold, fit positions, validation positions)
    if proto == "time":
        for v in (1, 2):
            va = np.flatnonzero(folds == v)
            fit = np.flatnonzero((folds < v) & (tim[tr] + hz < tim[tr][va].min())) if len(va) else []
            if len(va) and len(fit):
                mean, sd = np.nanmean(X[tr[fit]], 0), np.maximum(np.nanstd(X[tr[fit]], 0), 1e-3)
                outer.append((m.features_.scales(m.features_.c3(X, G, unit, order, mean, sd)[tr], catch_tr, parts["state"][tr], parts["uc"][tr], n_raw), fit, va))
    else:
        for g in np.unique(folds):
            outer.append((full, np.flatnonzero(folds != g), np.flatnonzero(folds == g)))
    oof = {k: np.full((len(tr), len(classes)), np.nan) for k in m.candidates}; fixed_jobs, tuned_jobs = [], []
    for fi_k, (sc, fit, va) in enumerate(outer):
        for s in m.scales:
            for l in m.learners:
                k = f"{s}_{l}"
                if l in TUNED:
                    tuned_jobs.append((l, inner_splits(sc[s], fit, proto, unit[tr], tim[tr], hz), sc[s][fit], ytr[fit], sc[s][va], (k, va, fi_k)))
                else:
                    fixed_jobs.append((l, sc[s][fit], ytr[fit], sc[s][va], (k, va)))
    res_f = Parallel(n_jobs=NJ)(delayed(_job)(l, seed, Xt, yt, Xq, classes, key) for l, Xt, yt, Xq, key in fixed_jobs)
    res_t = Parallel(n_jobs=NJ)(delayed(tuned_job)(l, seed, spl, Mf, yf, Mq, ytr, classes, key) for l, spl, Mf, yf, Mq, key in tuned_jobs)
    for (k, va), P, _, _, _ in res_f:
        oof[k][va] = P
    params_oof, studies = {}, {}
    for (k, va, fi_k), P, _, prm, info in res_t:
        oof[k][va] = P; params_oof[f"{k}|fold{fi_k}"] = prm; studies[f"{k}|fold{fi_k}"] = info
    val = ~np.isnan(oof[m.candidates[0]][:, 0])
    scores = {k: f1(ytr[val], classes[oof[k][val].argmax(1)], len(classes)) for k in m.candidates}
    members = sorted(m.candidates, key=lambda k: (-scores[k], m.candidates.index(k)))[: m.top]
    refit = []
    for k in members:
        s, l = k.split("_", 1)
        if l in TUNED:  # tune once more on all TRAIN with the outer folds as the inner scheme
            refit.append(delayed(tuned_job)(l, seed, [(sc[s], fit, va) for sc, fit, va in outer], full[s], ytr, full[s][:1], ytr, classes, (k, None, "refit")))
        else:
            refit.append(delayed(_job)(l, seed, full[s], ytr, full[s][:1], classes, k))
    fitted, params_refit = {}, {}
    for r in Parallel(n_jobs=NJ)(refit):
        if len(r) == 5 and isinstance(r[0], tuple):
            (k, _, _), _, f, prm, info = r; fitted[k] = f; params_refit[k] = prm; studies[f"{k}|refit"] = info
        else:
            k, _, f, _, _ = r; fitted[k] = f
    m.members_ = {k: fitted[k] for k in members}
    t_fit = time.perf_counter() - t0
    P = m.predict_proba(p["X"], p["unit"], p["order"], te, G=p["G"], time=p["time"])
    assert np.isfinite(P).all() and np.allclose(P.sum(1), 1, atol=1e-6)
    out.mkdir(parents=True, exist_ok=True); tmp = out / f".{task_id}__seed{base}.{os.getpid()}.npz"
    import lightgbm, optuna, sklearn  # noqa: E401
    np.savez_compressed(tmp, test_proba=P.astype(np.float32), classes=classes, test_index=te, members=np.array(members), candidates=np.array(m.candidates),
                        oof=np.stack([oof[k] for k in m.candidates]).astype(np.float32), val_mask=val, oof_f1=json.dumps(scores),
                        params_oof=json.dumps(params_oof), params_refit=json.dumps(params_refit), studies=json.dumps(studies),
                        seed_base=base, seed_actual=seed, timing=json.dumps(dict(fit_s=t_fit, tuning_s=sum(v["seconds"] for v in studies.values()))),
                        versions=json.dumps(dict(hicle=hicle.__version__, numpy=np.__version__, sklearn=sklearn.__version__, lightgbm=lightgbm.__version__, optuna=optuna.__version__, host=platform.node())))
    os.replace(tmp, dst)
    print(task_id, base, "members", members, f"{t_fit:.0f}s", flush=True)
