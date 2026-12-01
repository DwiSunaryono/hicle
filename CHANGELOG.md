# Changelog

## 1.0.0
- First release of HiCLE (historical context and learner ensemble): four context scales, seven fixed-setting learners,
  deployment-aligned inner validation (unit groups; forward time blocks with per-fold standardisation and horizon gap),
  and averaging of the five candidates with the highest out-of-fold F1.
- Command line `hicle demo`, `evaluate`, `fit`, `predict`; `hicle demo` runs the synthetic `pumps` example in seconds,
  `--example cmapss` and `--example occupancy` the bundled C-MAPSS FD001 and UCI Occupancy data (`--quick`, `--full`);
  `load_example` and a one-call `evaluate` for a first try in Python.
- Parallel fits chosen from the free CPU cores and memory (`--jobs`, `n_jobs` to set them by hand).
- Output in plain words: the four views of past rows and the seven models are named in full, scores are explained,
  and every demo ends with why HiCLE chose what it chose; `load_panel` and `split` turn a data frame into the arrays
  that `HiCLE` takes, and every example in the README runs as it is.
- Progress display on the terminal for every stage (bar, elapsed and remaining time) and a closing line per stage;
  `--quiet` on the command line, `verbose` in Python.
- catch22 features from a vendored copy of aeon 1.3.0, kept aligned with the evaluation.
- `reproduction/tuning/`: protocol, runners, per-task scores and evaluator of the fixed versus tuned learner comparison.
