"""Build the two bundled demo files from the public sources, with the label definitions of the HiCLE evaluation:
  cmapss_fd001.csv.gz  NASA C-MAPSS FD001 training file (public domain): one row per engine cycle; target = remaining
                       useful life of at most 30 cycles; unit = engine; time = cycle.
  occupancy.csv.gz     UCI Occupancy Detection (CC BY 4.0; Candanedo and Feldheim 2016): one row per minute (rounded,
                       duplicates dropped); target = room occupied 15 minutes ahead (empty where that label is not
                       available, so that the row serves as history only); time = minute index.
Usage: python tools/buat_data_demo.py <folder with train_FD001.txt> <folder with datatest.txt, datatraining.txt, datatest2.txt>"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "src" / "hicle" / "data"


def cmapss(src):
    d = pd.read_csv(Path(src) / "train_FD001.txt", sep=r"\s+", header=None)
    d.columns = ["engine", "cycle", "setting1", "setting2", "setting3"] + [f"sensor{i}" for i in range(1, 22)]
    d["target"] = ((d.groupby("engine").cycle.transform("max") - d.cycle) <= 30).astype(int)
    return d


def occupancy(src):
    D = pd.concat([pd.read_csv(Path(src) / f) for f in ("datatest.txt", "datatraining.txt", "datatest2.txt")], ignore_index=True)
    D["date"] = pd.to_datetime(D.date).dt.round("1min"); D = D.sort_values("date").drop_duplicates("date")
    m = ((D.date - D.date.min()) // pd.Timedelta("1min")).to_numpy(); fut = pd.Series(D.Occupancy.to_numpy(), index=m).reindex(m + 15).to_numpy()
    h = D.date.dt.hour + D.date.dt.minute / 60
    out = pd.DataFrame({"minute": m, "temperature": D.Temperature.to_numpy(), "humidity": D.Humidity.to_numpy(), "light": D.Light.to_numpy(), "co2": D.CO2.to_numpy(),
                        "humidity_ratio": D.HumidityRatio.to_numpy(), "hour_sin": np.sin(2 * np.pi * h / 24).to_numpy(), "hour_cos": np.cos(2 * np.pi * h / 24).to_numpy(),
                        "weekend": (D.date.dt.dayofweek >= 5).astype(int).to_numpy()})
    out["target"] = pd.array(np.where(np.isnan(fut), pd.NA, np.nan_to_num(fut)).astype(object), dtype="Int64")
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    c = cmapss(sys.argv[1]); c.to_csv(OUT / "cmapss_fd001.csv.gz", index=False); print("cmapss", c.shape, c.target.mean().round(3))
    o = occupancy(sys.argv[2]); o.to_csv(OUT / "occupancy.csv.gz", index=False); print("occupancy", o.shape, o.target.isna().sum(), "rows without label")
