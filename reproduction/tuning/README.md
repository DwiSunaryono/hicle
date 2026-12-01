# Tuned learners: protocol and reproduction

This folder holds the supplemental comparison of fixed and tuned learner settings in HiCLE. The main procedure keeps
fixed settings; this comparison measures what a nested hyperparameter search adds. Not shipped with the package.

## Design

- **Tasks:** the first task of each of the 34 evaluation datasets (`tasks.csv`), seed base 20118, paired with the fixed
  version on the same task and seed.
- **Tuned learners:** HGB, class-weighted HGB, LightGBM and class-weighted LightGBM at every context scale (16 of 28
  candidates). ExtraTrees, random forest and logistic regression keep their fixed settings.
- **Nested validation:** inside each outer fold of HiCLE, a study tunes on the fold's fit rows only, with an inner
  scheme of the same kind: unit-group folds of the fit units, or two forward blocks of the fit rows with the horizon gap.
  The best setting is fitted on the fold's fit rows and scores the held-out rows, so pooled out-of-fold F1 never
  includes rows seen during tuning. Each boosting member of the final committee is tuned once more on all TRAIN rows,
  with the outer folds as the inner scheme. TEST labels are not read by the runner.
- **Feature statistics:** the inner scheme uses the feature matrix of its outer fold, whose channel statistics come
  from the outer fit rows; these statistics are unsupervised and are not recomputed for each inner split.
- **Search:** Optuna 4.6.0, TPE sampler (seed = learner seed), the fixed setting enqueued as the first trial, at most
  20 trials, median pruner after each inner fold (5 startup trials), and a study stop after 8 trials without
  improvement.
- **Fallback:** a study without a usable inner split keeps the fixed setting and is recorded as untuned
  (48 of 1468 studies).

## Search spaces (integer and rate ranges on a log scale)

| Learner | Parameters |
|---|---|
| HGB (both weightings) | iterations 50–500, leaves 7–63, learning rate 0.01–0.3, L2 penalty 1e-3–10, min samples per leaf 5–100 |
| LightGBM (both weightings) | trees 100–800, leaves 7–127, learning rate 0.01–0.3, row subsample 0.5–1 (linear), column subsample 0.5–1 (linear), min child samples 5–100, L1 and L2 1e-8–10 (the lower end is read as 0) |

Fixed settings: HGB 150 iterations, 15 leaves, learning rate 0.05, L2 penalty 1, 20 samples per leaf; LightGBM 300 trees,
learning rate 0.05, 31 leaves, row and column subsample 0.8, 20 child samples, no L1 or L2 penalty.

## Files

- `run_tuned.py`: tuned runner for one task and seed base; writes TEST class probabilities, tuned parameters and study
  counts. With `N_TRIALS=1` it runs the fixed setting only; on a check task (adla_o0, Linux) this reproduced the
  fixed version exactly before the runs.
- `run_seed.py`: fixed runner for one task and seed base (also supplies the path mapping used by `run_tuned.py`).
- `eval_tuned.py`: contrasts from the per-task scores in `results/`: tuned minus fixed and each minus
  AutoGluon + TabPFN-3, dataset-level means, bootstrap over datasets (5000 draws, generator seed 20261120), Wilcoxon
  signed-rank test, and the median fit-time ratio for pairs whose two runs share a host.
- `results/tuned_per_task.csv`, `results/fixed_per_task.csv`: per-task macro F1 (binary) or weighted F1 (multiclass)
  on TEST, the comparator score, committee, fit time and an anonymised host label.
- `tasks.csv`: the 34 tasks with panel and asset digests (SHA-256).
- `requirements-tuning.txt`: package versions of the runs.

## Usage

Paths in `tasks.csv` are relative to the root that holds the panels and assets; `HICLE_PATHMAP` maps each prefix to
its local copy.

```bash
pip install -r requirements-tuning.txt
HICLE_PATHMAP="<path in tasks.csv>=><local copy>" python run_tuned.py tasks.csv <task_id> 20118 <out> [n_jobs]
python eval_tuned.py
```

`eval_tuned.py` reproduces the reported contrasts: tuned minus fixed +0.47 pp over 34 datasets (bootstrap interval
0.09 to 0.94), +0.89 pp over 18 new-unit datasets, and a median fit-time ratio of 9.8 over 17 same-host pairs.
