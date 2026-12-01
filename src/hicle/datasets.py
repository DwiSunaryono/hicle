"""Example data for HiCLE.

``load_example("pumps")`` returns a small synthetic panel that runs in seconds, in the spirit of the iris data for
tabular learning: 8 pumps, 200 time steps each, two sensors. Every pump has its own sensor level, so that the current
row alone says little about wear; a fault develops gradually, and the target marks a fault within the next 10 steps.

``load_example("cmapss")`` and ``load_example("occupancy")`` return the two bundled public examples.
"""
from __future__ import annotations

from importlib import resources

import numpy as np
import pandas as pd

ROLES = {
    "pumps": dict(target="fault_soon", time="step", unit="pump", static=None, protocol="unit", horizon=0),
    "cmapss": dict(target="target", time="cycle", unit="engine", static="setting1,setting2,setting3", protocol="unit", horizon=0),
    "occupancy": dict(target="target", time="minute", unit=None, static="hour_sin,hour_cos,weekend", protocol="time", horizon=15),
}


def _pumps(seed: int = 0, n_pumps: int = 8, n_steps: int = 200, lead: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(seed); rows = []
    for p in range(n_pumps):
        level_v, level_t = rng.normal(5, 1.5), rng.normal(60, 6)          # pump-specific sensor levels
        onset = int(rng.integers(n_steps // 2, n_steps - 30))            # wear starts here and grows
        wear = np.clip(np.arange(n_steps) - onset, 0, None) / 30.0
        vib = level_v + 0.8 * wear ** 1.5 + rng.normal(0, 0.35, n_steps)
        temp = level_t + 2.0 * wear + rng.normal(0, 1.0, n_steps)
        fault = wear >= 1.0                                              # the pump is in fault from this step on
        soon = np.array([fault[t + 1: t + 1 + lead].any() for t in range(n_steps)])
        rows.append(pd.DataFrame({"pump": f"P{p + 1}", "step": np.arange(n_steps), "vibration": vib.round(3), "temperature": temp.round(2), "fault_soon": soon.astype(int)}))
    return pd.concat(rows, ignore_index=True)


def load_example(name: str = "pumps") -> pd.DataFrame:
    """A data frame for one of the examples: 'pumps' (synthetic, seconds), 'cmapss', or 'occupancy'.
    The column roles are in ``hicle.datasets.ROLES[name]``."""
    if name == "pumps":
        return _pumps()
    files = {"cmapss": "cmapss_fd001.csv.gz", "occupancy": "occupancy.csv.gz"}
    if name not in files:
        raise ValueError(f"unknown example {name!r}; choose from {sorted(ROLES)}")
    return pd.read_csv(resources.files("hicle") / "data" / files[name])
