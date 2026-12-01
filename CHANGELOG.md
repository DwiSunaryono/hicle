# Changelog

## 1.0.0
- First release of HiCLE (historical context and learner ensemble): four context scales, seven fixed-setting learners,
  deployment-aligned inner validation (unit groups; forward time blocks with per-fold standardisation and horizon gap),
  and averaging of the five candidates with the highest out-of-fold F1.
- Command line `hicle demo`, `evaluate`, `fit`, `predict`; bundled C-MAPSS FD001 and UCI Occupancy examples; synthetic
  `pumps` example with `load_example` and a one-call `evaluate` for a first try.
- catch22 features from a vendored copy of aeon 1.3.0, kept aligned with the evaluation.
