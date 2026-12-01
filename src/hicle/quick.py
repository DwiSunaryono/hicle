"""One-call evaluation on a data frame, for a first try:

    from hicle import load_example, evaluate
    result = evaluate(load_example("pumps"), target="fault_soon", time="step", unit="pump", protocol="unit")
    print(result)
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import pandas as pd


@dataclass
class Result:
    """TEST F1 of HiCLE and of two simple references on the same split, and the five selected members."""
    f1: float
    references: dict
    members: list
    protocol: str
    n_train: int
    n_test: int
    model: object = None

    def __str__(self):
        from .names import label
        setting = "new units never seen in training" if self.protocol == "unit" else "a later period"
        lines = [f"HiCLE F1 on the test data: {self.f1:.2f} (0 to 100, higher is better; {setting}; "
                 f"trained on {self.n_train:,} rows, tested on {self.n_test:,} rows)"]
        lines += [f"  {name}: {v:.2f}  (HiCLE better by {self.f1 - v:+.2f})" for name, v in self.references.items()]
        lines.append("  The 5 combinations HiCLE chose:")
        lines += [f"    {label(k)}" for k in self.members]
        return "\n".join(lines)


class _Silent:
    def print(self, *args, **kwargs):
        pass


def evaluate(df: pd.DataFrame, target: str, time: str, unit: str | None = None, static: str | None = None, protocol: str = "unit",
             horizon: float = 0, test_share: float = 0.5, max_train: int = 5000, max_test: int = 10000, seed: int = 0,
             n_jobs: int = -1, verbose: bool = False) -> Result:
    """Split ``df`` by the protocol (half of the units, or the later part of the time range, go to TEST), fit HiCLE
    on TRAIN, and score it on TEST against LightGBM on the current row and HGB on a fixed short window."""
    from .cli import _console, evaluate as _run, load_panel, split, cap
    a = argparse.Namespace(target=target, time=time, unit=unit, static=static, protocol=protocol, horizon=horizon, jobs=n_jobs, seed=seed,
                           seed_learners=20118, test_share=test_share, max_train=max_train, max_test=max_test, quiet=not verbose)
    score, refs, m = _run(df, a, _console() if verbose else _Silent())
    panel = load_panel(df, target, time, unit, static); tr, te = split(panel, protocol, horizon, test_share, seed)
    return Result(score, refs, list(m.report_.members), protocol, len(cap(tr, max_train, seed)), len(cap(te, max_test, seed + 1)), m)
