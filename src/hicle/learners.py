"""The seven CPU learners of HiCLE, with fixed settings (no tuning per task)."""
from __future__ import annotations

import time

import numpy as np

LEARNERS = ("hgb", "hgbw", "lgb", "lgbw", "et", "rfw", "lrw")


def learner(name: str, seed: int):
    import lightgbm as lgb
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    imp = SimpleImputer(strategy="median", keep_empty_features=True)
    return {"hgb": lambda: HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=15, learning_rate=.05, l2_regularization=1, early_stopping=False, random_state=seed),
            "hgbw": lambda: HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=15, learning_rate=.05, l2_regularization=1, early_stopping=False, class_weight="balanced", random_state=seed),
            "lgb": lambda: lgb.LGBMClassifier(n_estimators=300, learning_rate=.05, num_leaves=31, subsample=.8, subsample_freq=1, colsample_bytree=.8, n_jobs=1, verbose=-1, random_state=seed),
            "lgbw": lambda: lgb.LGBMClassifier(n_estimators=300, learning_rate=.05, num_leaves=31, subsample=.8, subsample_freq=1, colsample_bytree=.8, class_weight="balanced", n_jobs=1, verbose=-1, random_state=seed),
            "et": lambda: make_pipeline(imp, ExtraTreesClassifier(n_estimators=300, min_samples_leaf=2, max_features="sqrt", n_jobs=1, random_state=seed)),
            "rfw": lambda: make_pipeline(imp, RandomForestClassifier(n_estimators=300, min_samples_leaf=2, max_features="sqrt", class_weight="balanced_subsample", n_jobs=1, random_state=seed)),
            "lrw": lambda: make_pipeline(imp, StandardScaler(), LogisticRegression(C=.1, class_weight="balanced", max_iter=3000))}[name]()


def clean(Xt: np.ndarray, Xq: np.ndarray, empty=None):
    """Non-finite values become missing, columns empty on the fit set become 0, and values are clipped to +-1e6."""
    Xt = np.where(np.isfinite(Xt), Xt, np.nan); Xq = np.where(np.isfinite(Xq), Xq, np.nan); empty = np.isnan(Xt).all(0) if empty is None else empty
    Xt[:, empty] = 0.; Xq[:, empty] = 0.
    return np.clip(Xt, -1e6, 1e6), np.clip(Xq, -1e6, 1e6), empty


def fit_predict(name: str, seed: int, Xt, yt, Xq, classes):
    """Fit one learner and return class probabilities on Xq, columns aligned to `classes`, plus fit and predict seconds.
    A fit set with one class predicts that class."""
    Xt, Xq, empty = clean(np.array(Xt, copy=True), np.array(Xq, copy=True)); P = np.zeros((len(Xq), len(classes)))
    if len(np.unique(yt)) == 1:
        P[:, np.searchsorted(classes, yt[0])] = 1.
        return P, dict(model=None, single=yt[0], empty=empty), 0., 0.
    m = learner(name, seed); t0 = time.perf_counter(); m.fit(Xt, yt); t1 = time.perf_counter()
    P[:, np.searchsorted(classes, m.classes_)] = m.predict_proba(Xq)
    return P, dict(model=m, single=None, empty=empty), t1 - t0, time.perf_counter() - t1


def predict(fitted: dict, X, classes):
    """Probabilities of a fitted learner (as returned by fit_predict) on new rows, columns aligned to `classes`."""
    P = np.zeros((len(X), len(classes)))
    if fitted["model"] is None:
        P[:, np.searchsorted(classes, fitted["single"])] = 1.
        return P
    _, Xq, _ = clean(np.zeros((1, X.shape[1])), np.array(X, copy=True), fitted["empty"])
    P[:, np.searchsorted(classes, fitted["model"].classes_)] = fitted["model"].predict_proba(Xq)
    return P
