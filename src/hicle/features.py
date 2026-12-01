"""Causal context features of HiCLE.

A panel holds rows with channels ``X`` (n x m), optional static columns ``G`` (n x g), a unit identifier ``unit`` and an
order ``order`` inside each unit (a time stamp or a row index). Every feature of row i uses rows of the same unit with
order up to that of row i, together with statistics fitted on a fit set.

Four context scales are built from three feature families:

* short-context: raw channels and static columns, cross-channel summaries of standardised channels, a causal rolling
  mean and standard deviation over the five previous rows, the one-step change, the same context statistics of the
  cross-channel summaries, and state features (channel dependence in windows of 5, 20, and 80 rows);
* long-context: catch22 summaries of the previous 160 rows and the current row of every channel, raw channels and static
  columns, and state features;
* joint: short-context features and catch22 summaries;
* unit-normalised: short-context features and, per channel, the deviation from the unit's cumulative mean, the deviation
  from the unit's baseline (mean of its first rows), and the cumulative z-score.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ROLL = 5          # previous rows in the short-context rolling statistics
STATE_WINDOWS = (5, 20, 80)
HISTORY = 160     # previous rows summarised by catch22
SCALES = ("short", "long", "joint", "shortu")


def cross(Z: np.ndarray) -> np.ndarray:
    """Cross-channel summary of standardised channels: max, mean, sd, median, second largest, max - median, min."""
    s = np.sort(Z, 1); med = np.median(Z, 1); second = s[:, -2] if Z.shape[1] > 1 else s[:, -1]
    return np.c_[s[:, -1], Z.mean(1), Z.std(1), med, second, s[:, -1] - med, s[:, 0]].astype(np.float32)


def context(X: np.ndarray, unit: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Causal rolling mean and sd over the previous ROLL rows of the same unit, and the change from the previous row."""
    o = np.lexsort((order, unit)); Xs = pd.DataFrame(X[o]); g = Xs.groupby(unit[o], sort=False); prev = g.shift(1)
    m = prev.groupby(unit[o], sort=False).rolling(ROLL, min_periods=1).mean().reset_index(level=0, drop=True).sort_index()
    s = prev.groupby(unit[o], sort=False).rolling(ROLL, min_periods=2).std().reset_index(level=0, drop=True).sort_index()
    C = np.c_[m.to_numpy(), s.to_numpy(), (Xs - prev).to_numpy()]; out = np.empty_like(C); out[o] = C
    return out.astype(np.float32)


def relation_state(X: np.ndarray, unit: np.ndarray, order: np.ndarray, w: int, batch: int = 256) -> np.ndarray:
    """Channel dependence over the w rows of the unit before the current row (the current row is excluded; rows before
    unit start are left out): mean, sd and max of absolute pairwise correlations, and the ratio of the two largest
    eigenvalues of the correlation matrix."""
    X = np.asarray(X, dtype=np.float64); out = np.zeros((len(X), 4), np.float32)
    if X.shape[1] < 2:
        return out
    ix = np.lexsort((order, unit)); edges = np.triu_indices(X.shape[1], 1)
    cuts = np.r_[0, np.flatnonzero(unit[ix][1:] != unit[ix][:-1]) + 1, len(ix)]
    for a, b in zip(cuts[:-1], cuts[1:]):
        q = ix[a:b]; values = X[q]
        for start in range(4, len(q), batch):
            pos = np.arange(start, min(start + batch, len(q))); inds = pos[:, None] - w + np.arange(w)[None, :]; valid = inds >= 0
            h = values[np.maximum(inds, 0)].copy(); h[~valid] = 0; n = valid.sum(1); mean = h.sum(1) / n[:, None]
            centered = np.where(valid[:, :, None], h - mean[:, None, :], 0)
            cov = np.einsum("bwi,bwj->bij", centered, centered, optimize=True); scale = np.sqrt(np.maximum(np.diagonal(cov, axis1=1, axis2=2), 0))
            with np.errstate(divide="ignore", invalid="ignore"):
                corr = cov / scale[:, :, None] / scale[:, None, :]
            corr = np.nan_to_num(np.clip(corr, -1, 1)); v = np.abs(corr[:, edges[0], edges[1]]); eigen = np.linalg.eigvalsh(corr)
            out[q[pos]] = np.stack([v.mean(1), v.std(1), v.max(1), eigen[:, -1] / np.maximum(eigen[:, -2], 1e-5)], 1)
    return out


def state_features(X: np.ndarray, unit: np.ndarray, order: np.ndarray) -> np.ndarray:
    return np.c_[tuple(relation_state(X.astype(np.float64), unit, order, w) for w in STATE_WINDOWS)]


def histories(X: np.ndarray, unit: np.ndarray, order: np.ndarray, targets: np.ndarray, length: int) -> np.ndarray:
    """For each target row, the previous `length` rows of its unit (zero padded at the front)."""
    d = X.shape[1]; out = np.zeros((len(targets), length, d), np.float32)
    ix = np.lexsort((order, unit)); pos = np.empty(len(X), int); pos[ix] = np.arange(len(ix))
    us = unit[ix]; starts = np.r_[0, np.flatnonzero(us[1:] != us[:-1]) + 1]; first = np.empty(len(ix), int)
    first[ix] = np.repeat(starts, np.diff(np.r_[starts, len(ix)]))
    for j, r in enumerate(targets):
        p = pos[r]; lo = max(first[r], p - length); h = ix[lo:p]; n = len(h)
        if n:
            out[j, length - n:] = X[h]
    return out


def unit_context(X: np.ndarray, unit: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Per unit, in row order, per channel: deviation from the expanding mean up to the current row, deviation from the
    mean of the unit's first min(t + 1, 5) rows, and the expanding z-score (0 while the running sd is zero). The row
    position inside the unit is not used."""
    X = X.astype(float); out = np.full((len(X), 3 * X.shape[1]), np.nan)
    for v in np.unique(unit):
        i = np.flatnonzero(unit == v); i = i[np.argsort(order[i], kind="stable")]; x = X[i]
        ok = np.isfinite(x); xs = np.where(ok, x, 0.); cnt = np.maximum(np.cumsum(ok, 0), 1); m = np.cumsum(xs, 0) / cnt
        sd = np.sqrt(np.maximum(np.cumsum(xs ** 2, 0) / cnt - m ** 2, 0)); b = m[np.minimum(np.arange(len(i)), 4)]
        out[i] = np.c_[x - m, x - b, np.where(sd > 1e-9, (x - m) / np.where(sd > 1e-9, sd, 1), 0.)]
    return out


class ContextFeatures:
    """Fits the standardisation statistics of the four scales and builds scale matrices for any rows of a panel.

    ``fit(X, unit, order, fit_rows, reference_rows=None)`` stores channel means and standard deviations of ``fit_rows``
    (for the cross-channel summaries) and of ``reference_rows`` (for the catch22 input; ``fit_rows`` when omitted)."""

    def __init__(self, n_jobs: int = 2):
        self.n_jobs = n_jobs

    def fit(self, X, unit, order, fit_rows, reference_rows=None):
        X = np.asarray(X, np.float32); ref = fit_rows if reference_rows is None else reference_rows
        self.c3_mean_ = np.nanmean(X[fit_rows], 0); self.c3_sd_ = np.maximum(np.nanstd(X[fit_rows], 0), 1e-3)
        self.ref_mean_ = np.nanmean(X[ref], 0); self.ref_sd_ = np.maximum(np.nanstd(X[ref], 0), 1e-4)
        return self

    def c3(self, X, G, unit, order, mean=None, sd=None):
        """Short-context matrix for every panel row: raw, cross-channel summaries, their rolling context."""
        X = np.asarray(X, np.float32); raw = np.c_[X, np.asarray(G, np.float32)]
        mean = self.c3_mean_ if mean is None else mean; sd = self.c3_sd_ if sd is None else sd
        s = cross(np.clip(np.nan_to_num((X - mean) / sd), -20, 20))
        return np.c_[raw, s, context(X, unit, order), context(s, unit, order)].astype(np.float32)

    def catch22(self, X, unit, order, rows, progress=None):
        """catch22 summaries of the previous HISTORY rows and the current row, in batches of 256 rows;
        ``progress(n)``, when given, is called after each batch with its number of rows."""
        from ._catch22 import Catch22  # vendored aeon 1.3.0 implementation, aligned with the evaluation
        X = np.asarray(X, np.float32); xn = np.nan_to_num((X - self.ref_mean_) / self.ref_sd_, nan=0, posinf=0, neginf=0)
        ext = Catch22(n_jobs=self.n_jobs)

        def seq(ix):
            return np.ascontiguousarray(np.concatenate([histories(xn, unit, order, ix, HISTORY), xn[ix, None, :]], axis=1).transpose(0, 2, 1))
        ext.fit(seq(rows[: min(32, len(rows))]))  # Catch22 is stateless; fit only sets the transformer up
        out = []
        for j in range(0, len(rows), 256):
            out.append(np.asarray(ext.transform(seq(rows[j:j + 256])), dtype=np.float32))
            if progress:
                progress(len(rows[j:j + 256]))
        return np.concatenate(out)

    def panel_parts(self, X, G, unit, order):
        """Row-wise parts that do not depend on fitted statistics: state and unit-normalised context."""
        return dict(state=state_features(np.asarray(X), unit, order), uc=unit_context(np.asarray(X), unit, order))

    @staticmethod
    def scales(c3_rows, catch_rows, state_rows, uc_rows, n_raw):
        """The four scale matrices of the given rows."""
        short = np.c_[c3_rows, state_rows]
        return {"short": short, "long": np.c_[catch_rows, c3_rows[:, :n_raw], state_rows], "joint": np.c_[c3_rows, catch_rows, state_rows],
                "shortu": np.c_[short, uc_rows]}
