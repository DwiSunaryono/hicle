# HiCLE

**Historical context and learner ensemble with joint selection for sensor and event stream classification.**

HiCLE classifies rows of sensor and event streams (machines, patients, subjects, stations) for two deployment
settings: a **new unit** that contributed no training row, and a **later period**. It builds 28 candidates from four
historical context scales and seven fixed-setting CPU learners, scores every candidate with inner validation that
follows the deployment setting, and averages the class probabilities of the five candidates with the highest
out-of-fold F1. Runs on CPU with fixed learner settings.

| Context scale | Features |
|---|---|
| short-context | current row, cross-channel summaries, rolling mean and sd over 5 previous rows, one-step change, channel-dependence state (windows of 5, 20, 80 rows) |
| long-context | catch22 summaries of the previous 160 rows, current row, state |
| joint | short-context and catch22 summaries |
| unit-normalised | short-context and, per channel, deviation from the unit's cumulative mean, from its baseline, and the cumulative z-score |

Every feature of a row uses rows of the same unit up to that row only.

| Deployment setting | Inner validation |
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

A small synthetic example, in the spirit of the iris data: 8 pumps, 200 time steps each, two sensors (vibration and
temperature). Every pump has its own sensor level, so that the current row alone says little; wear builds up slowly, and
the target is a fault within the next 10 steps. TEST pumps contributed no training row.

```python
from hicle import load_example, evaluate

df = load_example("pumps")          # columns: pump, step, vibration, temperature, fault_soon
print(df.head())

result = evaluate(df, target="fault_soon", time="step", unit="pump", protocol="unit")
print(result)                       # TEST F1 of HiCLE, two simple references, and the five selected members
```

or, from the command line:

```bash
hicle demo --example pumps
```

In this example, the selected members use the unit-normalised scale: comparing each pump with its own past removes the
pump-specific sensor level that misleads a model looking at the current row only.

## Quick start

```bash
hicle demo                      # synthetic pumps, new units: about 10 s
hicle demo --example cmapss     # real data, new units: NASA C-MAPSS FD001, engines never seen in training (about a minute)
hicle demo --example occupancy  # real data, later period: UCI Occupancy, room occupied 15 minutes ahead (about 15 s)
```

`--quick` uses fewer rows on the real examples, and `--full` the row caps of the evaluation (TRAIN up to 5,000 rows,
TEST up to 10,000), which takes several minutes. Times are for a desktop CPU with 4 to 16 cores; the first run adds
10 to 20 s once, while the catch22 features are compiled.

Every demo prints TEST F1 of HiCLE against LightGBM on the current row only and HGB on a fixed short window, the five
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

One CSV row per observation. Name the class column, the time column, and (for several machines, patients or
stations) the unit column. Columns listed in `--static` describe a row but are not channels; every other numeric
column is a channel. Rows with an empty target serve as history only.

```bash
# score HiCLE on a split of your file (half of the units, or the later half of the time range, go to TEST)
hicle evaluate --data engines.csv --target failure_soon --time cycle --unit engine --static setting1,setting2 --protocol unit
hicle evaluate --data room.csv --target occupied_15min --time minute --protocol time --horizon 15

# fit on every labelled row and predict a new file (history rows of the same units in that file)
hicle fit --data engines.csv --target failure_soon --time cycle --unit engine --protocol unit --out model.joblib
hicle predict --model model.joblib --data new_engines.csv --out predictions.csv
```

`--max-train` (default 5000) caps the training rows used for selection and fitting.

## Python

```python
import numpy as np
from hicle import HiCLE

m = HiCLE(protocol="unit", n_jobs=-1)
m.fit(X, y, unit, order, train_rows, G=static)            # arrays over the whole panel; rows used: train_rows
proba = m.predict_proba(X, unit, order, test_rows, G=static)
print(m.report_.members, m.report_.oof_f1)
```

## Citation

If you use HiCLE, please cite the software (see `CITATION.cff`) and the accompanying article.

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
