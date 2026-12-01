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
from .progress import Stage

EXAMPLES = {
    "pumps": dict(file=None, target="fault_soon", time="step", unit="pump", static=None, protocol="unit", horizon=0,
                  about="Pumps (synthetic, seconds): 8 pumps, 200 steps, vibration and temperature; every pump has its own sensor level; target = fault within the next 10 steps; TEST pumps have no training row."),
    "cmapss": dict(file="cmapss_fd001.csv.gz", target="target", time="cycle", unit="engine", static="setting1,setting2,setting3", protocol="unit", horizon=0,
                   about="NASA C-MAPSS FD001: turbofan engines; target = remaining useful life of at most 30 cycles; TEST engines have no training row."),
    "occupancy": dict(file="occupancy.csv.gz", target="target", time="minute", unit=None, static="hour_sin,hour_cos,weekend", protocol="time", horizon=15,
                      about="UCI Occupancy Detection: one office room per minute; target = room occupied 15 minutes ahead; TEST follows TRAIN in time."),
}


def _console():
    try:
        from rich.console import Console
        return Console()
    except ImportError:
        return None


def _print(con, text):
    (con.print if con else print)(text)


def load_panel(df: pd.DataFrame, target: str, time: str, unit: str | None, static: str | None):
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
                order=df[time].to_numpy(), labels=np.asarray(classes), channels=chans, static=stat)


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


def _baselines(panel, tr, te, classes, seed, verbose=1):
    """Two simple references on the same rows: LightGBM on the current row only, and HGB on the short-context scale."""
    X, G, u, o = panel["X"], panel["G"], panel["unit"], panel["order"]; ytr, yte = panel["y"][tr], panel["y"][te]
    raw = np.c_[X, G]; out = {}
    with Stage("simple references", 2, 2, verbose) as bar:
        P = fit_predict("lgb", seed, raw[tr], ytr, raw[te], classes)[0]; out["LightGBM, current row only"] = f1(yte, classes[P.argmax(1)], len(classes))
        bar.step(1, "LightGBM, current row")
        f = ContextFeatures().fit(X, u, o, tr); c3 = f.c3(X, G, u, o); st = f.panel_parts(X, G, u, o)["state"]
        P = fit_predict("hgb", seed, np.c_[c3[tr], st[tr]], ytr, np.c_[c3[te], st[te]], classes)[0]; out["HGB, fixed short window"] = f1(yte, classes[P.argmax(1)], len(classes))
        bar.step(1, "HGB, fixed short window"); bar.note = "LightGBM on the current row and HGB on a fixed short window"
    return out


def evaluate(df, a, con, title=None):
    panel = load_panel(df, a.target, a.time, a.unit, a.static); tr, te = split(panel, a.protocol, a.horizon, a.test_share, a.seed)
    tr, te = cap(tr, a.max_train, a.seed), cap(te, a.max_test, a.seed + 1)
    if len(np.unique(panel["y"][tr])) < 2:
        raise SystemExit("TRAIN holds one class only; change --test-share or the data")
    _print(con, f"\n[bold]{title or 'HiCLE evaluation'}[/]" if con else f"\n{title or 'HiCLE evaluation'}")
    _print(con, f"rows {len(df)}, channels {len(panel['channels'])}, static {len(panel['static'])}, units {len(np.unique(panel['unit']))}, "
                f"protocol {a.protocol}{f', horizon {a.horizon}' if a.protocol == 'time' else ''}; TRAIN {len(tr)} rows, TEST {len(te)} rows")
    t0 = _time.perf_counter(); v = 0 if getattr(a, "quiet", False) else 1
    m = HiCLE(protocol=a.protocol, horizon=a.horizon, seed=a.seed_learners, n_jobs=a.jobs, verbose=v).fit(panel["X"], panel["y"], panel["unit"], panel["order"], tr, G=panel["G"])
    pred = m.predict(panel["X"], panel["unit"], panel["order"], te, G=panel["G"]); score = f1(panel["y"][te], pred, len(m.classes_)); t_fit = _time.perf_counter() - t0
    refs = _baselines(panel, tr, te, m.classes_, a.seed_learners, v)
    rows = [("HiCLE (five members)", score)] + list(refs.items())
    metric = "macro F1" if len(m.classes_) == 2 else "weighted F1"
    if con:
        from rich.table import Table
        tb = Table(title=f"TEST {metric} (%)"); tb.add_column("Predictor"); tb.add_column(metric, justify="right"); tb.add_column("HiCLE minus", justify="right")
        for name, v in rows:
            tb.add_row(name, f"{v:.2f}", "" if name.startswith("HiCLE") else f"{score - v:+.2f}")
        con.print(tb)
        mt = Table(title="Selected members (out-of-fold F1 on TRAIN)"); mt.add_column("Scale"); mt.add_column("Learner"); mt.add_column("OOF F1", justify="right")
        for k in m.report_.members:
            s, l = k.split("_", 1); mt.add_row(s, l, f"{m.report_.oof_f1[k]:.2f}")
        con.print(mt)
    else:
        for name, v in rows:
            print(f"{name:32s} {v:6.2f}")
        print("members:", ", ".join(m.report_.members))
    folds = "3 time blocks, blocks 1 and 2 validated forward in time" if a.protocol == "time" else f"{m.report_.inner_folds} folds of training units"
    _print(con, f"inner validation: {folds}; validated rows {m.report_.validated_rows}; "
                f"wall time {t_fit:.0f} s (features {m.report_.seconds['features']:.0f} s)")
    return score, refs, m


def _demo_takeaway(con, example, score, refs):
    best = max(refs.values()); lines = [f"HiCLE reached {score:.2f} against {best:.2f} for the stronger simple reference ({score - best:+.2f} points)."]
    lines.append("Inner validation followed the deployment setting: " + ("forward time blocks with a 15-minute label gap for a later period." if example == "occupancy"
                 else "folds of training units for units never seen in training."))
    nxt = {"pumps": "cmapss (real engines, about a minute)", "cmapss": "occupancy (a real new-period task)", "occupancy": "cmapss (a real new-unit task)"}[example]
    lines.append(f"Next: hicle demo --example {nxt}, or run hicle evaluate on a CSV of your own.")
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
                                  max_test=10000 if a.full else 800 if a.quick else 1500, quiet=a.quiet)
        _print(con, ex["about"]); score, refs, _ = evaluate(df, args, con, title=f"HiCLE demo: {a.example}"); _demo_takeaway(con, a.example, score, refs)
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
        _print(con, f"saved {a.out}; members: {', '.join(m.report_.members)}")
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
            out.to_csv(a.out, index=False); _print(con, f"wrote {len(out)} predictions to {a.out}")
        else:
            print(out.to_csv(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
