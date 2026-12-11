import numpy as np
import pandas as pd

from hicle import HiCLE
from hicle.cli import main
from hicle.features import ContextFeatures


def panel(n_units=6, n=80, m=3, seed=0):
    rng = np.random.default_rng(seed); X, u, o, y = [], [], [], []
    for k in range(n_units):
        x = np.cumsum(rng.normal(size=(n, m)), 0) + k; X.append(x); u += [k] * n; o += list(range(n)); y += list((x[:, 0] > np.median(x[:, 0])).astype(int))
    return np.vstack(X).astype(np.float32), np.array(u), np.array(o), np.array(y)


def test_features_are_causal():
    X, u, o, _ = panel(); f = ContextFeatures().fit(X, u, o, np.arange(len(X)))
    rows = np.flatnonzero((u == 2) & (o < 40)); before = [f.c3(X, np.zeros((len(X), 0)), u, o)[rows], f.catch22(X, u, o, rows),
                                                         *[v[rows] for v in f.panel_parts(X, None, u, o).values()]]
    X2 = X.copy(); later = (u == 2) & (o >= 40); X2[later] = np.random.default_rng(1).normal(size=(later.sum(), X.shape[1])) * 50
    after = [f.c3(X2, np.zeros((len(X), 0)), u, o)[rows], f.catch22(X2, u, o, rows), *[v[rows] for v in f.panel_parts(X2, None, u, o).values()]]
    for a, b in zip(before, after):
        np.testing.assert_allclose(np.nan_to_num(a), np.nan_to_num(b))


def test_fit_predict_unit_and_time():
    X, u, o, y = panel(); small = dict(scales=("short", "shortu", "long"), learners=("hgb", "lrw"), top=2, n_jobs=1)
    tr = np.flatnonzero(u < 4); te = np.flatnonzero(u >= 4)
    m = HiCLE(protocol="unit", **small).fit(X, y, u, o, tr); p = m.predict_proba(X, u, o, te)
    assert p.shape == (len(te), 2) and np.allclose(p.sum(1), 1) and len(m.report_.members) == 2
    tr = np.flatnonzero(o < 50); te = np.flatnonzero(o >= 55)
    m = HiCLE(protocol="time", horizon=2, **small).fit(X, y, u, o, tr); assert m.predict(X, u, o, te).shape == (len(te),)
    assert m.report_.validated_rows < len(tr)  # block 0 is never validated forward


def test_cli_evaluate(tmp_path, capsys):
    X, u, o, y = panel(n_units=6, n=60); df = pd.DataFrame(X, columns=["a", "b", "c"]); df["unit"] = u; df["t"] = o; df["y"] = y
    df.loc[df.index[:3], "y"] = np.nan  # rows without a label serve as history only
    f = tmp_path / "d.csv"; df.to_csv(f, index=False)
    assert main(["evaluate", "--data", str(f), "--target", "y", "--time", "t", "--unit", "unit", "--protocol", "unit", "--jobs", "1", "--max-train", "200"]) == 0
    assert "HiCLE" in capsys.readouterr().out


def test_quick_evaluate_on_pumps():
    from hicle import evaluate, load_example
    r = evaluate(load_example("pumps"), target="fault_soon", time="step", unit="pump", protocol="unit", n_jobs=1)
    assert 0 <= r.f1 <= 100 and len(r.members) == 5 and "HiCLE F1 on the test data" in str(r)


def test_f1_metric():
    import pytest
    from sklearn.metrics import f1_score
    from hicle.model import f1
    y = np.array([0] * 8 + [1] + [2]); p = np.array([0] * 8 + [0] + [2])
    assert np.isclose(f1(y, p, 3), 100 * f1_score(y, p, average="macro"))  # default since 1.1.0
    assert np.isclose(f1(y, p, 3, "mixed"), 100 * f1_score(y, p, average="weighted"))  # the 1.0.0 rule
    assert np.isclose(f1(y[:9], p[:9], 2, "mixed"), f1(y[:9], p[:9], 2))  # two classes: both rules agree
    with pytest.raises(ValueError):
        HiCLE(metric="weighted")
