"""HiCLE: joint selection of historical context scales and learners, with validation aligned with the deployment
setting, and averaging of the probabilities of the five candidates with the highest out-of-fold F1.

Two deployment protocols are supported:

* ``protocol="unit"``: prediction for units (machines, patients, subjects, stations) without training rows. Inner
  validation uses three folds formed from groups of training units. When a fold lacks a training class, the folds are
  rebuilt so that every fold holds every class (see ``unit_folds``). Channel standardisation of each fold uses the
  fold's training rows.
* ``protocol="time"``: prediction for a later period. Inner validation is forward in time: training rows are split into
  three consecutive blocks, block 1 is scored by candidates fitted on block 0 and block 2 by candidates fitted on blocks
  0 and 1. Channel standardisation of each fold uses the fold's training rows, and training rows whose label horizon
  reaches the validation block are left out.

``protocol="time-blocked"`` reproduces an earlier non-shuffled K-fold over three time blocks and is kept for comparison.
"""
from __future__ import annotations

import time as _time
from dataclasses import dataclass, field

import numpy as np
from joblib import Parallel, delayed

from .features import SCALES, ContextFeatures
from .learners import LEARNERS, fit_predict, predict
from .names import label
from .progress import Stage, say

SEED = 20118


def f1(y, pred, n_classes: int, metric: str = "macro") -> float:
    """F1 in percent. ``metric="macro"`` (default since 1.1.0): macro-F1 for every task, averaged over the classes
    present in the true or predicted labels. ``metric="mixed"``: the 1.0.0 rule, macro for two classes and weighted
    (by class support) for more."""
    from sklearn.metrics import f1_score
    if metric not in ("macro", "mixed"):
        raise ValueError("metric must be 'macro' or 'mixed'")
    return 100 * f1_score(y, pred, average="macro" if metric == "macro" or n_classes == 2 else "weighted")


def _assign(unit_train, k, seed):
    perm = np.random.default_rng(seed).permutation(np.unique(unit_train)); grp = {u: i % k for i, u in enumerate(perm)}
    return np.array([grp[u] for u in unit_train])


def _complete(fold, y, classes):
    return all(np.isin(classes, y[fold == g]).all() for g in np.unique(fold))


def unit_folds(unit_train: np.ndarray, y_train: np.ndarray | None = None, seed: int = 777) -> np.ndarray:
    """Inner folds from groups of training units: a random permutation of the units, assigned in turn to three folds.
    With ``y_train``, folds that leave a training class out of some fold are rebuilt: with m the smallest number of
    training units that hold a class, three folds for m >= 3 and two folds for m = 2, from the first permutation
    (seeds ``seed`` to ``seed + 199``) whose folds hold every class; for m = 1 the three folds are kept, because that
    class sits in one unit."""
    fold = _assign(unit_train, 3, seed)
    if y_train is None:
        return fold
    y_train = np.asarray(y_train); classes = np.unique(y_train)
    if _complete(fold, y_train, classes):
        return fold
    m = min(len(np.unique(unit_train[y_train == c])) for c in classes)
    if m < 2:
        return fold
    k = 3 if m >= 3 else 2
    for s in range(seed, seed + 200):
        f = _assign(unit_train, k, s)
        if _complete(f, y_train, classes):
            return f
    return fold


def time_blocks(time_train: np.ndarray) -> np.ndarray:
    """Three consecutive blocks by the tertiles of training time."""
    return np.digitize(time_train, np.quantile(time_train, [1 / 3, 2 / 3]), right=True)


def plan_jobs(n_jobs, data_bytes: float):
    """Parallel fits from what the machine has free: usable CPU cores (one is left for the system) and available memory
    (each fit is given about 30 times the size of its feature matrix, at least 300 MB). An explicit ``n_jobs`` is capped
    by the cores. Every fit is single-threaded, so results do not depend on the number of jobs. Returns (jobs, text)."""
    import os
    import psutil
    try:
        cores = len(os.sched_getaffinity(0))
    except AttributeError:                               # not available on Windows and macOS
        cores = os.cpu_count() or 1
    free = psutil.virtual_memory().available
    per_job = max(300e6, 30 * float(data_bytes))
    auto = max(1, min(cores - 1, int(free // per_job)))
    jobs = auto if n_jobs in (None, -1) else max(1, min(int(n_jobs), cores))
    return jobs, f"{cores} CPU cores and {free / 1e9:.1f} GB free memory, so {jobs} models are trained at the same time"


def _job(name, seed, Xt, yt, Xq, classes, rows):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        P, fitted, a, b = fit_predict(name, seed, Xt, yt, Xq, classes)
    return rows, P, fitted, a, b


@dataclass
class Report:
    """What a fit has chosen and measured."""
    protocol: str
    classes: list
    oof_f1: dict = field(default_factory=dict)
    members: list = field(default_factory=list)
    inner_folds: int = 0
    validated_rows: int = 0
    seconds: dict = field(default_factory=dict)


class HiCLE:
    """Joint selection of context scale and learner with deployment-aligned inner validation.

    Arrays cover a whole panel (training rows, rows to predict, and their history): ``X`` (n x m channels), ``G``
    (n x g static columns, optional), ``unit`` (n), ``order`` (n, order inside a unit), ``time`` (n, used for time blocks
    and horizons; ``order`` when omitted). ``fit`` uses the rows in ``train_rows``; ``predict_proba`` the rows asked for.
    """

    def __init__(self, protocol: str = "unit", horizon: float = 0, top: int = 5, seed: int = SEED, n_jobs: int = -1,
                 scales=SCALES, learners=LEARNERS, verbose: int = 0, metric: str = "macro"):
        if protocol not in ("unit", "time", "time-blocked"):
            raise ValueError("protocol must be 'unit', 'time' or 'time-blocked'")
        if metric not in ("macro", "mixed"):
            raise ValueError("metric must be 'macro' or 'mixed'")
        self.metric = metric  # selection score on out-of-fold rows; "mixed" reproduces the 1.0.0 rule
        self.protocol, self.horizon, self.top, self.seed, self.n_jobs = protocol, horizon, top, seed, n_jobs
        self.verbose = verbose  # 0 silent; 1 progress bar and stage lines on stderr
        self.scales, self.learners = tuple(scales), tuple(learners)
        self.candidates = [f"{s}_{l}" for s in self.scales for l in self.learners]

    # -- features ---------------------------------------------------------------------------------------------------
    def _panel(self, X, G, unit, order, time):
        X = np.asarray(X, np.float32); G = np.zeros((len(X), 0), np.float32) if G is None else np.asarray(G, np.float32)
        unit = np.asarray(unit); order = np.asarray(order); time = order if time is None else np.asarray(time)
        return X, G, unit, order, time

    def _scale_rows(self, c3_all, catch, parts, rows, n_raw):
        return self.features_.scales(c3_all[rows], catch, parts["state"][rows], parts["uc"][rows], n_raw)

    # -- fit --------------------------------------------------------------------------------------------------------
    def fit(self, X, y, unit, order, train_rows, G=None, time=None, reference_rows=None, folds=None):
        t_start = _time.perf_counter(); X, G, unit, order, time = self._panel(X, G, unit, order, time)
        tr = np.asarray(train_rows); y = np.asarray(y); ytr = y[tr].astype(int); classes = np.unique(ytr); n_raw = X.shape[1] + G.shape[1]
        self.features_ = ContextFeatures().fit(X, unit, order, tr, reference_rows); self.n_raw_ = n_raw; self.classes_ = classes
        use_catch = any(s in ("long", "joint") for s in self.scales); n_b = -(-len(tr) // 256) if use_catch else 0
        with Stage("1/4 Reading past rows", 2 + n_b, 2 * 256 + len(tr) * use_catch, self.verbose) as st:
            c3_all = self.features_.c3(X, G, unit, order); st.step(256, "short window of each row")
            parts = self.features_.panel_parts(X, G, unit, order); st.step(256, "each unit's own baseline")
            st.what = "long history (first run also compiles, once)"
            catch_tr = self.features_.catch22(X, unit, order, tr, progress=lambda n: st.step(n, "long history of 160 rows")) if use_catch \
                else np.zeros((len(tr), 0), np.float32)
            full = self._scale_rows(c3_all, catch_tr, parts, tr, n_raw)
            st.note = f"four views for {len(tr):,} training rows"
        t_feat = _time.perf_counter()

        jobs_n, plan = plan_jobs(self.n_jobs, max(m.nbytes for m in full.values())); self.jobs_used_ = jobs_n
        if self.verbose:
            say(f"Computer: {plan}")
        if folds is None:
            folds = unit_folds(unit[tr], ytr) if self.protocol == "unit" else time_blocks(time[tr])
        oof = {k: np.full((len(tr), len(classes)), np.nan) for k in self.candidates}; jobs = []
        if self.protocol == "time":  # forward folds: C3 refitted on each fold's training rows, horizon gap
            for v in (1, 2):
                va = np.flatnonzero(folds == v)
                if not len(va):
                    continue
                fit = np.flatnonzero((folds < v) & (time[tr] + self.horizon < time[tr][va].min()))
                if not len(fit):
                    continue  # the horizon gap leaves no earlier training row: this block is not validated
                mean, sd = np.nanmean(X[tr[fit]], 0), np.maximum(np.nanstd(X[tr[fit]], 0), 1e-3)
                sc = self.features_.scales(self.features_.c3(X, G, unit, order, mean, sd)[tr], catch_tr, parts["state"][tr], parts["uc"][tr], n_raw)
                for s in self.scales:
                    for l in self.learners:
                        jobs.append((f"{s}_{l}", l, sc[s][fit], ytr[fit], sc[s][va], va))
        else:
            for g in np.unique(folds):
                va = np.flatnonzero(folds == g); fit = np.flatnonzero(folds != g)
                if self.protocol == "unit":  # C3 standardised with the fold's training rows
                    mean, sd = np.nanmean(X[tr[fit]], 0), np.maximum(np.nanstd(X[tr[fit]], 0), 1e-3)
                    sc = self.features_.scales(self.features_.c3(X, G, unit, order, mean, sd)[tr], catch_tr, parts["state"][tr], parts["uc"][tr], n_raw)
                else:  # time-blocked: kept as the earlier procedure, for comparison
                    sc = full
                for s in self.scales:
                    for l in self.learners:
                        jobs.append((f"{s}_{l}", l, sc[s][fit], ytr[fit], sc[s][va], va))
        fit_s = 0.
        with Stage("2/4 Testing 28 combinations", len(jobs), len(jobs), self.verbose) as st:
            for (k, va), P, _, a, b in Parallel(n_jobs=jobs_n, return_as="generator_unordered")(
                    delayed(_job)(l, self.seed, Xt, yt, Xq, classes, (k, va)) for k, l, Xt, yt, Xq, va in jobs):
                oof[k][va] = P; fit_s += a + b; st.step(1, label(k))
            rounds = len(jobs) // max(len(self.candidates), 1)
            st.note = (f"each scored on held-back units, {rounds} rounds" if self.protocol == "unit"
                       else f"each scored on later parts of the training period, {rounds} rounds")
        val = ~np.isnan(oof[self.candidates[0]][:, 0])
        scores = {k: f1(ytr[val], classes[oof[k][val].argmax(1)], len(classes), self.metric) for k in self.candidates}
        members = sorted(self.candidates, key=lambda k: (-scores[k], self.candidates.index(k)))[: self.top]
        with Stage("3/4 Training the 5 best", len(members), len(members), self.verbose) as st:
            final = []
            for r in Parallel(n_jobs=jobs_n, return_as="generator")(
                    delayed(_job)(k.split("_", 1)[1], self.seed, full[k.split("_", 1)[0]], ytr, full[k.split("_", 1)[0]][:1], classes, k) for k in members):
                final.append(r); st.step(1, label(r[0]))
            st.note = "now on all training rows"
        self.members_ = {k: fitted for k, _, fitted, _, _ in final}
        self.report_ = Report(self.protocol, classes.tolist(), scores, members, len(np.unique(folds)), int(val.sum()),
                              dict(features=t_feat - t_start, candidates=fit_s + sum(a + b for _, _, _, a, b in final), total=_time.perf_counter() - t_start))
        self._oof = oof; self._val = val
        return self

    # -- predict ----------------------------------------------------------------------------------------------------
    def predict_proba(self, X, unit, order, rows, G=None, time=None):
        X, G, unit, order, time = self._panel(X, G, unit, order, time); rows = np.asarray(rows)
        need_catch = any(k.split("_", 1)[0] in ("long", "joint") for k in self.members_); n_b = -(-len(rows) // 256) if need_catch else 0
        with Stage("4/4 Predicting", 3 + n_b, 3 * 256 + len(rows) * need_catch, self.verbose) as st:
            c3_all = self.features_.c3(X, G, unit, order); st.step(256, "short window of each row")
            parts = self.features_.panel_parts(X, G, unit, order); st.step(256, "each unit's own baseline")
            st.what = "long history (first run also compiles, once)"
            catch = self.features_.catch22(X, unit, order, rows, progress=lambda n: st.step(n, "long history of 160 rows")) if need_catch \
                else np.zeros((len(rows), 0), np.float32)
            sc = self._scale_rows(c3_all, catch, parts, rows, self.n_raw_)
            P = sum(predict(f, sc[k.split("_", 1)[0]], self.classes_) for k, f in self.members_.items()) / len(self.members_)
            st.step(256, "averaging the 5 models"); st.note = f"{len(rows):,} rows"
        return P

    def predict(self, X, unit, order, rows, G=None, time=None):
        return self.classes_[self.predict_proba(X, unit, order, rows, G, time).argmax(1)]
