"""Command line: hicle demo | evaluate | fit | predict.

  hicle demo [--example pumps|cmapss|occupancy] [--quick | --full] [--jobs N]
  hicle evaluate --data file.csv --target y --time t [--unit u] [--static a,b] --protocol unit|time [--horizon h]
  hicle fit      --data file.csv --target y --time t [--unit u] [--static a,b] --protocol unit|time [--horizon h] --out model.joblib
  hicle predict  --model model.joblib --data file.csv [--out predictions.csv]

A CSV holds one row per observation. --target names the class column (rows with an empty target serve as history
only), --time the order of rows inside a unit (and the time used by the new-period protocol), --unit the machine,
patient, subject or station (one unit when omitted), and --static columns that describe the row but are not channels
(settings, time of day). Every other numeric column is a channel.
"""
from __future__ import annotations

import argparse
import sys
import time as _time
from importlib import resources

import numpy as np
import pandas as pd

from . import __version__
from .features import ContextFeatures
from .learners import fit_predict
from .model import HiCLE, f1
from .names import describe
from .progress import Stage

EXAMPLES = {
    "pumps": dict(file=None, target="fault_soon", time="step", unit="pump", static=None, protocol="unit", horizon=0, noun=("pump", "pumps"),
                  about="Example: 8 pumps (synthetic data), 200 time steps each, with a vibration and a temperature sensor.\n"
                        "Goal: warn when a pump will fail within the next 10 steps, for pumps the model has never seen."),
    "cmapss": dict(file="cmapss_fd001.csv.gz", target="target", time="cycle", unit="engine", static="setting1,setting2,setting3", protocol="unit", horizon=0,
                   noun=("engine", "engines"),
                   about="Example: NASA C-MAPSS FD001, 100 simulated jet engines run until failure, 21 sensors each.\n"
                         "Goal: flag an engine in its last 30 cycles before failure, for engines the model has never seen."),
    "occupancy": dict(file="occupancy.csv.gz", target="target", time="minute", unit=None, static="hour_sin,hour_cos,weekend", protocol="time", horizon=15,
                      noun=("room", "rooms"),
                      about="Example: UCI Occupancy, one office room measured every minute (light, CO2, temperature, humidity).\n"
                            "Goal: predict whether the room will be occupied 15 minutes ahead, on days after the training period."),
}


def _console():
    try:
        from rich.console import Console
        return Console()
    except ImportError:
        return None


def _print(con, text):
    (con.print if con else print)(text)


def load_panel(df: pd.DataFrame, target: str, time: str, unit: str | None = None, static: str | None = None):
    """Arrays of a panel from a data frame: X (channels), G (static), y (-1 where the target is empty), unit, order."""
    stat = [c for c in (static.split(",") if static else []) if c]
    for c in [target, time] + ([unit] if unit else []) + stat:
        if c not in df.columns:
            raise SystemExit(f"column '{c}' not found; columns are: {', '.join(df.columns)}")
    skip = {target, time, unit, *stat}; chans = [c for c in df.columns if c not in skip and pd.api.types.is_numeric_dtype(df[c])]
    if not chans:
        raise SystemExit("no numeric channel columns left after target, time, unit and static columns")
    yv = df[target]; labelled = yv.notna().to_numpy(); codes, classes = pd.factorize(yv[labelled], sort=True); y = np.full(len(df), -1); y[labelled] = codes
    u = pd.factorize(df[unit], sort=True)[0] if unit else np.zeros(len(df), int)
    return dict(X=df[chans].to_numpy(np.float32), G=df[stat].to_numpy(np.float32) if stat else np.zeros((len(df), 0), np.float32), y=y, unit=u,
                order=df[time].to_numpy(), labels=_tidy(np.asarray(classes)), channels=chans, static=stat)


def _tidy(labels):
    """Class names as written by the user: whole-number floats (1.0) are shown as integers (1)."""
    if labels.dtype.kind == "f" and np.all(np.mod(labels, 1) == 0):
        return labels.astype(np.int64)
    return labels


def split(panel, protocol, horizon, test_share, seed):
    """TRAIN and TEST rows: half of the units (new-unit protocol), or the later part of the time range (new-period)."""
    lab = np.flatnonzero(panel["y"] >= 0); t = panel["order"]; u = panel["unit"]
    if protocol == "unit":
        uu = np.random.default_rng(seed).permutation(np.unique(u)); n_test = max(1, int(round(test_share * len(uu))))
        if len(uu) < 2:
            raise SystemExit("the new-unit protocol needs at least two units")
        test_units = set(uu[:n_test].tolist()); is_test = np.isin(u, list(test_units))
        return lab[~is_test[lab]], lab[is_test[lab]]
    cut = np.quantile(t[lab], 1 - test_share)
    return lab[t[lab] + horizon <= cut], lab[t[lab] > cut]


def cap(rows, n, seed):
    if n and len(rows) > n:
        rows = np.sort(np.random.default_rng(seed).choice(rows, n, replace=False))
    return rows


REF_NOW = "LightGBM on the current row only (no history)"
REF_WIN = "Gradient boosting on a fixed short window"


def _baselines(panel, tr, te, classes, seed, verbose=1):
    """Two simple references on the same rows: LightGBM on the current row only, and HGB on the short-context scale."""
    X, G, u, o = panel["X"], panel["G"], panel["unit"], panel["order"]; ytr, yte = panel["y"][tr], panel["y"][te]
    raw = np.c_[X, G]; out = {}
    with Stage("Comparison: 2 simple models", 2, 2, verbose) as bar:
        P = fit_predict("lgb", seed, raw[tr], ytr, raw[te], classes)[0]; out[REF_NOW] = f1(yte, classes[P.argmax(1)], len(classes))
        bar.step(1, "LightGBM on the current row")
        f = ContextFeatures().fit(X, u, o, tr); c3 = f.c3(X, G, u, o); st = f.panel_parts(X, G, u, o)["state"]
        P = fit_predict("hgb", seed, np.c_[c3[tr], st[tr]], ytr, np.c_[c3[te], st[te]], classes)[0]; out[REF_WIN] = f1(yte, classes[P.argmax(1)], len(classes))
        bar.step(1, "gradient boosting on a short window"); bar.note = "same rows, no choice of views or models"
    return out


def _plural(n, one, many):
    return f"{n:,} {one if n == 1 else many}"


def evaluate(df, a, con, title=None):
    panel = load_panel(df, a.target, a.time, a.unit, a.static); tr, te = split(panel, a.protocol, a.horizon, a.test_share, a.seed)
    tr, te = cap(tr, a.max_train, a.seed), cap(te, a.max_test, a.seed + 1)
    if len(np.unique(panel["y"][tr])) < 2:
        raise SystemExit("The training part holds only one class; change --test-share or the data.")
    one, many = getattr(a, "noun", None) or ("unit", "units"); u = panel["unit"]; nch = len(panel["channels"])
    _print(con, f"\n[bold]{title or 'HiCLE evaluation'}[/]" if con else f"\n{title or 'HiCLE evaluation'}")
    extra = f" and {_plural(len(panel['static']), 'extra column', 'extra columns')}" if panel["static"] else ""
    if a.protocol == "unit":
        _print(con, f"Data: {len(df):,} rows from {_plural(len(np.unique(u)), one, many)}, {_plural(nch, 'sensor channel', 'sensor channels')}{extra}.\n"
                    f"Training on {len(tr):,} rows from {_plural(len(np.unique(u[tr])), one, many)}; testing on {len(te):,} rows from "
                    f"{_plural(len(np.unique(u[te])), 'other ' + one, 'other ' + many)} that HiCLE never sees while training.")
    else:
        ahead = f", {a.horizon:g} time steps ahead" if a.horizon else ""
        _print(con, f"Data: {len(df):,} rows, {_plural(nch, 'sensor channel', 'sensor channels')}{extra}.\n"
                    f"Training on {len(tr):,} rows from the earlier period; testing on {len(te):,} rows from the later period{ahead}.")
    _print(con, "HiCLE tries 28 combinations (4 views of the past rows x 7 models), tests each one the way it will be used, "
                "and keeps the 5 best.\n")
    t0 = _time.perf_counter(); v = 0 if getattr(a, "quiet", False) else 1
    m = HiCLE(protocol=a.protocol, horizon=a.horizon, seed=a.seed_learners, n_jobs=a.jobs, verbose=v).fit(panel["X"], panel["y"], panel["unit"], panel["order"], tr, G=panel["G"])
    pred = m.predict(panel["X"], panel["unit"], panel["order"], te, G=panel["G"]); score = f1(panel["y"][te], pred, len(m.classes_))
    refs = _baselines(panel, tr, te, m.classes_, a.seed_learners, v); t_all = _time.perf_counter() - t0
    rows = [("HiCLE (average of its 5 best combinations)", score)] + list(refs.items())
    held = f"held-back {many}" if a.protocol == "unit" else "later parts of the training period"
    if con:
        from rich.table import Table
        tb = Table(title="\nScore on the test data", caption="F1 score from 0 to 100, higher is better; it weighs missed events and false alarms together.",
                   caption_justify="left")
        tb.add_column("Model"); tb.add_column("F1", justify="right"); tb.add_column("HiCLE better by", justify="right")
        for name, val in rows:
            tb.add_row(f"[bold]{name}[/]" if name.startswith("HiCLE") else name, f"{val:.2f}", "" if name.startswith("HiCLE") else f"{score - val:+.2f}")
        con.print(tb)
        mt = Table(title="\nThe 5 combinations HiCLE chose", caption=f"Score while choosing: F1 on {held}, inside the training data.", caption_justify="left")
        mt.add_column("View of the past rows"); mt.add_column("Model"); mt.add_column("Score while choosing", justify="right")
        for k in m.report_.members:
            view, model = describe(k); mt.add_row(view, model, f"{m.report_.oof_f1[k]:.2f}")
        con.print(mt)
    else:
        print("\nScore on the test data (F1, 0 to 100, higher is better)")
        for name, val in rows:
            print(f"  {name:48s} {val:6.2f}" + ("" if name.startswith("HiCLE") else f"   HiCLE better by {score - val:+.2f}"))
        print("The 5 combinations HiCLE chose:")
        for k in m.report_.members:
            view, model = describe(k); print(f"  {model} on {view}  (score while choosing {m.report_.oof_f1[k]:.2f})")
    _print(con, f"Total time: {t_all:.0f} s.")
    return score, refs, m


def _demo_takeaway(con, example, score, refs, members):
    one, many = EXAMPLES[example]["noun"]; best_name = max(refs, key=refs.get); best = refs[best_name]
    diff = score - best
    lines = [f"HiCLE scored {score:.2f}, " + (f"{diff:.2f} points higher than" if diff >= 0 else f"{-diff:.2f} points lower than") + f" the better simple model ({best:.2f})."]
    views = [k.split("_", 1)[0] for k in members]
    if sum(v == "shortu" for v in views) >= 3:
        lines.append(f"Why: every {one} has its own normal sensor level. HiCLE chose views that compare each {one} with its own past, "
                     "which a model reading only the current row, or a short window, cannot do.")
    elif sum(v in ("long", "joint") for v in views) >= 3:
        lines.append("Why: HiCLE chose views with the long history (the last 160 rows), which show slow trends that the current "
                     "row and a short window miss.")
    else:
        lines.append("Why: HiCLE tested 28 combinations and averaged the 5 that did best, instead of relying on one fixed model.")
    if EXAMPLES[example]["protocol"] == "unit":
        lines.append(f"It chose them by testing on whole {many} left out of training: the same situation as a new {one} in use.")
    else:
        lines.append("It chose them by testing on later parts of the training period: the same situation as predicting the future.")
    nxt = {"pumps": "hicle demo --example cmapss     (real jet engines, about a minute)",
           "cmapss": "hicle demo --example occupancy  (a real room, predicting the future)",
           "occupancy": "hicle demo --example cmapss     (real jet engines never seen in training)"}[example]
    lines += ["", f"Next: {nxt}", "  or: hicle evaluate --data your_file.csv --target ... --time ... --unit ... --protocol unit"]
    if con:
        from rich.panel import Panel
        con.print(Panel("\n".join(lines), title="What this demo shows", border_style="green", expand=False))
    else:
        print("\n".join(lines))


def _common(s):
    s.add_argument("--target", required=True, help="class column; rows with an empty value serve as history only")
    s.add_argument("--time", required=True, help="order of rows inside a unit; also the time of the new-period protocol")
    s.add_argument("--unit", default=None, help="unit column (machine, patient, subject, station); one unit when omitted")
    s.add_argument("--static", default=None, help="comma-separated columns that are not channels (settings, time of day)")
    s.add_argument("--protocol", choices=("unit", "time"), required=True, help="unit: TEST units have no training row; time: TEST follows TRAIN")
    s.add_argument("--horizon", type=float, default=0, help="label horizon in time units (rows whose label reaches a later block are left out)")
    s.add_argument("--jobs", type=int, default=-1, help="parallel candidate fits (-1 = from the free CPU cores and memory)")
    s.add_argument("--seed", type=int, default=0, help="seed of the TRAIN/TEST split and of row caps")
    s.add_argument("--seed-learners", type=int, default=20118, help="seed of the learners")
    s.add_argument("--quiet", action="store_true", help="no progress bar or stage lines")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hicle", description="HiCLE: historical context and learner ensemble with joint selection for sensor and event stream classification")
    ap.add_argument("--version", action="version", version=f"hicle {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("demo", help="run HiCLE on a bundled public example")
    s.add_argument("--example", choices=sorted(EXAMPLES), default="pumps", help="pumps (synthetic, seconds; default), cmapss (real engines, new units), occupancy (real room, later period)")
    s.add_argument("--quick", action="store_true", help="fewer rows on the real examples (TRAIN 800, TEST 800)")
    s.add_argument("--full", action="store_true", help="rows as in the evaluation (TRAIN up to 5000, TEST up to 10000); takes minutes")
    s.add_argument("--jobs", type=int, default=-1, help="parallel candidate fits (-1 = from the free CPU cores and memory)"); s.add_argument("--quiet", action="store_true", help="no progress bar or stage lines")
    s = sub.add_parser("evaluate", help="split a CSV into TRAIN and TEST by the protocol and score HiCLE against two simple references")
    s.add_argument("--data", required=True); _common(s)
    s.add_argument("--test-share", type=float, default=0.5); s.add_argument("--max-train", type=int, default=5000); s.add_argument("--max-test", type=int, default=10000)
    s = sub.add_parser("fit", help="fit HiCLE on every labelled row of a CSV and save it")
    s.add_argument("--data", required=True); _common(s); s.add_argument("--out", required=True); s.add_argument("--max-train", type=int, default=5000)
    s = sub.add_parser("predict", help="predict the rows of a CSV with a saved model (history rows in the same file)")
    s.add_argument("--model", required=True); s.add_argument("--data", required=True); s.add_argument("--out", default=None)
    s.add_argument("--rows", choices=("all", "unlabelled"), default="all", help="rows to predict")
    s.add_argument("--quiet", action="store_true", help="no progress bar or stage lines")
    a = ap.parse_args(argv); con = _console()

    if a.cmd == "demo":
        from .datasets import load_example
        ex = EXAMPLES[a.example]; df = load_example(a.example)
        args = argparse.Namespace(target=ex["target"], time=ex["time"], unit=ex["unit"], static=ex["static"], protocol=ex["protocol"], horizon=ex["horizon"], jobs=a.jobs,
                                  seed=0, seed_learners=20118, test_share=0.5, max_train=5000 if a.full else 800 if a.quick else 1500,
                                  max_test=10000 if a.full else 800 if a.quick else 1500, quiet=a.quiet,
                                  noun=ex["noun"])
        _print(con, ex["about"]); score, refs, m = evaluate(df, args, con, title=f"HiCLE demo: {a.example}")
        _demo_takeaway(con, a.example, score, refs, m.report_.members)
    elif a.cmd == "evaluate":
        evaluate(pd.read_csv(a.data), a, con)
    elif a.cmd == "fit":
        import joblib
        df = pd.read_csv(a.data); panel = load_panel(df, a.target, a.time, a.unit, a.static)
        tr = cap(np.flatnonzero(panel["y"] >= 0), a.max_train, a.seed)
        m = HiCLE(protocol=a.protocol, horizon=a.horizon, seed=a.seed_learners, n_jobs=a.jobs, verbose=0 if a.quiet else 1).fit(
            panel["X"], panel["y"], panel["unit"], panel["order"], tr, G=panel["G"])
        m._oof = m._val = None; m.verbose = 0
        joblib.dump(dict(model=m, columns=dict(target=a.target, time=a.time, unit=a.unit, static=a.static), labels=panel["labels"], version=__version__), a.out)
        from .names import label
        _print(con, f"Saved the model to {a.out}. The 5 combinations HiCLE chose:")
        for k in m.report_.members:
            _print(con, f"  - {label(k)}")
        _print(con, f"Use it with: hicle predict --model {a.out} --data new_rows.csv --out predictions.csv")
    elif a.cmd == "predict":
        import joblib
        b = joblib.load(a.model); c = b["columns"]; df = pd.read_csv(a.data)
        if c["target"] not in df.columns:
            df[c["target"]] = np.nan
        panel = load_panel(df, c["target"], c["time"], c["unit"], c["static"]); rows = np.arange(len(df)) if a.rows == "all" else np.flatnonzero(panel["y"] < 0)
        b["model"].verbose = 0 if a.quiet else 1
        P = b["model"].predict_proba(panel["X"], panel["unit"], panel["order"], rows, G=panel["G"]); lab = b["labels"]
        out = pd.DataFrame({"row": rows, "prediction": lab[P.argmax(1)]}); out[[f"p_{x}" for x in lab]] = P
        if a.out:
            out.to_csv(a.out, index=False)
            _print(con, f"Wrote {len(out):,} predictions to {a.out}: 'row' is the row number in the input file, 'prediction' the "
                        f"predicted class, and each 'p_' column the probability of one class.")
        else:
            print(out.to_csv(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
