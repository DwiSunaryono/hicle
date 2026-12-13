# Changelog

## 1.2.0
- Adds `reproduction/paper/`: the scripts that regenerate every analysis result, table, and figure of the accompanying
  article from the stored candidate predictions, a verification script, the dataset manifest with SHA-256 digests of the
  prepared panels, and the split-integrity audit. The stored predictions are archived on Zenodo.
- Library code is unchanged from 1.1.0 apart from the version number.

## 1.1.0
- Selection score: macro-F1 for every task (the classes present in the true or predicted labels carry equal weight).
  1.0.0 used macro-F1 for two classes and support-weighted F1 for more; `HiCLE(metric="mixed")` and
  `f1(..., metric="mixed")` keep that rule for comparison.
- Unit protocol: the cross-channel standardisation of the short-context features is fitted on the training rows of
  each inner fold, as in the time protocol, instead of on all training rows. The final refit still uses all training
  rows, so predictions change only through the selected candidates.
- Unit protocol: `unit_folds(unit_train, y_train)` rebuilds the inner folds when a fold lacks a training class. With m
  the smallest number of training units holding a class, three folds for m >= 3 and two folds for m = 2, from the
  first unit permutation (seeds 777 to 976) whose folds hold every class; for m = 1 the three folds are kept.
  `HiCLE.fit` passes the training labels; calling `unit_folds` without labels keeps the 1.0.0 folds.
- Reproduces the corrected per-task results of the accompanying article (identical inner folds on all 160 new-unit
  tasks; identical committee and F1 on the checked tasks).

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
