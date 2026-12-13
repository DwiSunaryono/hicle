# HiCLE

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24725029.svg)](https://doi.org/10.5281/zenodo.24725029)

**Historical context and learner ensemble with joint selection for sensor and event stream classification**

HiCLE predicts an event from sensor readings over time: a machine about to fail, a room about to be occupied, a
patient whose signal changes. It is made for the two situations met in practice: a **new unit** (a machine, patient or
station that was not in the training data) and a **later period** (the future of units already seen).

How it works, in short: HiCLE builds four views of the past rows of every unit, tries each view with seven standard
models (28 combinations), tests every combination the way it will be used (on units held back from training, or on a
later part of the training period), and averages the predictions of the five best. It runs on a normal CPU, needs no
GPU and no tuning, and a progress bar shows every step.

| View of the past rows (code) | What it contains |
|---|---|
| short window (`short`) | current row, cross-channel summaries, rolling mean and sd over 5 previous rows, one-step change, channel-dependence state (windows of 5, 20, 80 rows) |
| long history (`long`) | catch22 summaries of the previous 160 rows, current row, state |
| short window + long history (`joint`) | the two above together |
| short window + each unit's own baseline (`shortu`) | short window and, per channel, deviation from the unit's cumulative mean, from its baseline, and the cumulative z-score |

Every feature of a row uses rows of the same unit up to that row only.

| Situation | How each combination is tested while choosing |
|---|---|
| new unit (`--protocol unit`) | three folds formed from groups of training units |
| later period (`--protocol time`) | three consecutive time blocks; block 1 scored by candidates fitted on block 0, block 2 by candidates fitted on blocks 0 and 1; standardisation per fold; rows whose label horizon reaches a later block are left out |

## Installation

> If `pip install hicle` reports "No matching distribution found" although Python is 3.10 or later, install from
> GitHub instead: `pip install https://github.com/DwiSunaryono/hicle/archive/refs/heads/main.zip`.

Python 3.10 or later (check with `python3 --version`). Installing into a fresh virtual environment keeps HiCLE apart
from other projects. HiCLE runs on the CPU only, so no GPU library is needed. Choose your system:

<details open>
<summary><b>Linux</b></summary>

```bash
python3 -m venv ~/hicle-env
source ~/hicle-env/bin/activate
pip install --upgrade pip
pip install hicle
hicle demo
```

If `python3 -m venv` reports that `ensurepip` is missing (Debian, Ubuntu), install it first with
`sudo apt install python3-venv`.
</details>

<details>
<summary><b>macOS</b></summary>

```bash
brew install libomp python@3.12
python3.12 -m venv ~/hicle-env
source ~/hicle-env/bin/activate
pip install --upgrade pip
pip install hicle
hicle demo
```

The `python3` that ships with macOS is Python 3.9, which is too old for HiCLE (pip then reports "No matching
distribution found for hicle"); the commands above use Python 3.12 from Homebrew. LightGBM needs the OpenMP library
(`libomp`).
</details>

<details>
<summary><b>Windows (Command Prompt)</b></summary>

Type or paste **one line at a time** and press Enter after each line:

```bat
py -m venv %USERPROFILE%\hicle-env
%USERPROFILE%\hicle-env\Scripts\activate
python -m pip install --upgrade pip
pip install hicle
hicle demo
```

If the first line gives an error, for example "'py' is not recognized" or "Unable to create process using ...", use
`python` instead of `py`:

```bat
python -m venv %USERPROFILE%\hicle-env
```

In PowerShell, activate with `$env:USERPROFILE\hicle-env\Scripts\Activate.ps1` instead (if scripts are blocked, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once). The Command Prompt does not treat `#` as a comment, so do
not paste comments after a command. Commands written for Linux, such as `source` or `~/`, do not work here.
</details>

<details>
<summary><b>Latest version from GitHub (any system)</b></summary>

In place of `pip install hicle`, the current state of this repository can be installed without git:

```bash
pip install https://github.com/DwiSunaryono/hicle/archive/refs/heads/main.zip
```
</details>

Each time you open a new terminal, activate the environment again (the second line above) before using `hicle`.
`hicle --version` prints the installed version.

## Try it in 30 seconds

A small synthetic example, in the spirit of the iris data: 8 pumps, 200 time steps each, with a vibration and a
temperature sensor. Every pump has its own normal sensor level, so the current reading alone says little; wear builds
up slowly, and the goal is to warn of a fault within the next 10 steps. The 4 test pumps are never seen in training.

```python
from hicle import load_example, evaluate

df = load_example("pumps")          # columns: pump, step, vibration, temperature, fault_soon
print(df.head())

result = evaluate(df, target="fault_soon", time="step", unit="pump", protocol="unit")
print(result)                       # macro-F1 of HiCLE and of two simple models, and the 5 combinations it chose
```

or, from the command line:

```bash
hicle demo
```

HiCLE chooses mostly the view *short window + each unit's own baseline*: comparing each pump with its own past removes
the pump-specific sensor level that misleads a model reading only the current row.

## Quick start

```bash
hicle demo                      # synthetic pumps, new units: about 10 s
hicle demo --example cmapss     # real data, new units: NASA C-MAPSS FD001, engines never seen in training (about a minute)
hicle demo --example occupancy  # real data, later period: UCI Occupancy, room occupied 15 minutes ahead (about 15 s)
```

`--quick` uses fewer rows on the real examples, and `--full` the row caps of the evaluation (TRAIN up to 5,000 rows,
TEST up to 10,000), which takes several minutes. Times are for a desktop CPU with 4 to 16 cores; the first run adds
10 to 20 s once, while the catch22 features are compiled.

Every demo prints TEST macro-F1 of HiCLE against LightGBM on the current row only and HGB on a fixed short window, the five
selected members, and a short panel, *What this demo shows*, that names the next example to try.

While it runs, a progress bar on the terminal shows each stage: context features of the training rows, inner
validation (28 candidates over 3 folds, fitted in parallel), refitting of the five members, and
prediction, with the elapsed time and an estimate of the remaining time. A short line closes every stage. `--quiet`
turns this off; in Python, pass `verbose=1` to `HiCLE` for the same display.

The number of parallel fits is chosen from what the machine has free: all usable CPU cores but one, reduced when the
available memory would not hold that many fits (about 30 times the size of the feature matrix each, at least 300 MB).
The first line of the run reports the choice. `--jobs N` (`n_jobs=N` in Python) sets it by hand. Every fit is
single-threaded, so the results do not depend on the number of parallel fits.

## Your own data

Your file needs one row per measurement (one time step of one machine, patient or station), with:

| Option | Column in your file | Example |
|---|---|---|
| `--target` | what to predict; leave a cell empty when the answer is unknown (that row is then used as history only) | `failure_soon` (0 or 1) |
| `--time` | the order of the rows: a time stamp, cycle or step number | `cycle` |
| `--unit` | which machine, patient or station the row belongs to (leave out for a single unit) | `engine` |
| `--static` | columns that describe the row but are not sensor readings, separated by commas (optional) | `setting1,setting2` |
| `--protocol` | `unit` to predict for units not in the training data; `time` to predict a later period | `unit` |
| `--horizon` | with `--protocol time`: how far ahead the target looks, in the units of `--time` | `15` |

Every other numeric column is treated as a sensor channel. The commands below are a template: replace the file and
column names with yours (the [Examples](#examples) section has a version that runs as it is).

```bash
# score HiCLE on your file: half of the units (or the later half of the time range) are kept for testing
hicle evaluate --data engines.csv --target failure_soon --time cycle --unit engine --static setting1,setting2 --protocol unit
hicle evaluate --data room.csv --target occupied_15min --time minute --protocol time --horizon 15

# train on all labelled rows, save the model, and predict a new file (include the earlier rows of the same units)
hicle fit --data engines.csv --target failure_soon --time cycle --unit engine --protocol unit --out model.joblib
hicle predict --model model.joblib --data new_engines.csv --out predictions.csv
```

`--max-train` (default 5000) caps the training rows used for choosing and training; `--jobs` sets the number of
models trained at the same time (by default chosen from the free CPU cores and memory).

## Examples

Each example runs as it is (`pip install hicle` first). Times are for a desktop CPU with 16 cores; with fewer cores
they grow, and the first run adds 10 to 20 s once. `verbose=1` shows the progress bar.

**New units: real jet engines (about 40 s).** NASA C-MAPSS FD001, shipped with the package: 100 engines run until
failure, 21 sensors. Half of the engines are kept for testing, so HiCLE is scored on engines it has never seen:

```python
import numpy as np
from hicle import HiCLE, f1, load_example, load_panel, split
from hicle.names import label

df = load_example("cmapss")              # one row per engine and cycle; target = last 30 cycles before failure
p = load_panel(df, target="target", time="cycle", unit="engine", static="setting1,setting2,setting3")
train, test = split(p, protocol="unit", horizon=0, test_share=0.5, seed=0)    # half of the engines go to TEST
rng = np.random.default_rng(0)
train, test = rng.choice(train, 1500, replace=False), rng.choice(test, 1500, replace=False)   # fewer rows: quick

m = HiCLE(protocol="unit", verbose=1).fit(p["X"], p["y"], p["unit"], p["order"], train, G=p["G"])
pred = m.predict(p["X"], p["unit"], p["order"], test, G=p["G"])
print("Macro-F1 on engines never seen in training:", round(f1(p["y"][test], pred, len(m.classes_)), 2))
for k in m.report_.members:              # the 5 combinations HiCLE chose
    print("  ", label(k))
```

**A later period, with probabilities (about 15 s).** UCI Occupancy, shipped with the package: one office room per
minute. HiCLE is trained on the earlier days and predicts, 15 minutes ahead, whether the room will be occupied on the
later days:

```python
import numpy as np
from hicle import HiCLE, f1, load_example, load_panel, split

df = load_example("occupancy")
p = load_panel(df, target="target", time="minute", unit=None, static="hour_sin,hour_cos,weekend")
train, test = split(p, protocol="time", horizon=15, test_share=0.5, seed=0)  # earlier half trains, later half tests
rng = np.random.default_rng(0)
train, test = rng.choice(train, 1500, replace=False), rng.choice(test, 1500, replace=False)

m = HiCLE(protocol="time", horizon=15, verbose=1).fit(p["X"], p["y"], p["unit"], p["order"], train, G=p["G"])
proba = m.predict_proba(p["X"], p["unit"], p["order"], test, G=p["G"])
print("class names:", p["labels"])      # the columns of proba, in this order
print(proba[:5].round(3))
print("Macro-F1 on the later period:", round(f1(p["y"][test], proba.argmax(1), len(m.classes_)), 2))
```

**Fit once, save, and predict new units later.** Pumps P1 to P4 are used for training; P5 to P8 arrive later:

```python
import joblib
import numpy as np
from hicle import HiCLE, load_example, load_panel

df = load_example("pumps")
old, new = df[df.pump.isin(["P1", "P2", "P3", "P4"])], df[df.pump.isin(["P5", "P6", "P7", "P8"])]
p = load_panel(old, target="fault_soon", time="step", unit="pump")
m = HiCLE(protocol="unit", verbose=1).fit(p["X"], p["y"], p["unit"], p["order"], np.flatnonzero(p["y"] >= 0))
joblib.dump(m, "pumps_model.joblib")

m = joblib.load("pumps_model.joblib")
q = load_panel(new, target="fault_soon", time="step", unit="pump")
proba = m.predict_proba(q["X"], q["unit"], q["order"], np.arange(len(new)))
print(new.assign(fault_probability=proba[:, 1].round(3)).tail())
```

**Command line with your own CSV file.** This writes the pumps example to a CSV file, then evaluates, fits and
predicts:

```bash
python -c "from hicle import load_example; load_example('pumps').to_csv('pumps.csv', index=False)"
hicle evaluate --data pumps.csv --target fault_soon --time step --unit pump --protocol unit
hicle fit --data pumps.csv --target fault_soon --time step --unit pump --protocol unit --out pumps.joblib
hicle predict --model pumps.joblib --data pumps.csv --out pumps_predictions.csv
```

On Windows, run each line separately. In the prediction file, `prediction` is the predicted class and the `p_` columns
are the class probabilities.

## Citation

Please cite the accompanying article if you use HiCLE; the full reference will be added once it is published. The
software is archived on Zenodo, where each release has its own DOI: [10.5281/zenodo.24725029](https://doi.org/10.5281/zenodo.24725029)
always points to the latest version, version 1.1.0 has DOI [10.5281/zenodo.25097875](https://doi.org/10.5281/zenodo.25097875),
and version 1.0.0 has DOI [10.5281/zenodo.24725030](https://doi.org/10.5281/zenodo.24725030).
See `CITATION.cff`.

## License

MIT. `src/hicle/_catch22.py` is derived from aeon 1.3.0 (BSD 3-Clause, see `LICENSES/`), so that catch22 values stay aligned
with the evaluation of HiCLE. Demo data: NASA C-MAPSS (public domain) and UCI Occupancy Detection
(CC BY 4.0); see `src/hicle/data/README.md`.

## Reproduction

The package versions in `requirements-reproduction.txt` are pinned to the versions used for the evaluation. On
checked tasks of both protocols, feature values and selected members matched the evaluation. Newer versions of
numpy, pandas or the learners can move scores slightly, mostly through the logistic-regression candidates:

```bash
pip install -r requirements-reproduction.txt hicle
```

The folder [`reproduction/tuning/`](reproduction/tuning/) holds the comparison of fixed and tuned learner settings
reported in the accompanying article: the protocol, the runners, the per-task scores, and `eval_tuned.py`, which
recomputes the reported contrasts from those scores (see [`reproduction/tuning/README.md`](reproduction/tuning/README.md)).

The folder [`reproduction/paper/`](reproduction/paper/) regenerates every analysis result, table, and figure of the
accompanying article from the stored candidate predictions: `run_all.sh` runs the analysis, table, and figure scripts,
and `verify.py` compares the outputs with the published tables and figures. The stored predictions and per-task results
(about 8.1 GB) are archived on Zenodo ([doi:10.5281/zenodo.25146584](https://doi.org/10.5281/zenodo.25146584)); see
[`reproduction/paper/README.md`](reproduction/paper/README.md) for the steps, the dataset manifest with SHA-256 digests,
and the data that cannot be redistributed.
