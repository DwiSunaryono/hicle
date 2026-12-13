# Reproduction package: opportunity–regret analysis of historical context selection (HiCLE)

This package regenerates every analysis result, table, and figure of the article *An Opportunity-Regret Analytics
Framework for Historical Context Selection in Predictive Decision-Making* from the stored candidate predictions. No
model is trained by `run_all.sh`. The HiCLE method itself is the Python package `hicle` (PyPI, version 1.1.0), which
rebuilds features and candidate predictions from prepared panels.

Version numbers: `hicle==1.1.0` is the Python package pinned for reproduction (its library code is identical to
1.2.0); 1.2.0 is the repository release that adds these reproduction materials.

## Getting the data

This folder holds the scripts and small files of the package. The complete package, with the stored candidate
predictions and per-task results (about 8.1 GB), is archived on Zenodo: [doi:10.5281/zenodo.25146584](https://doi.org/10.5281/zenodo.25146584). Download the seven `hicle_reproduction_part*.zip` files, check them against `SHA256SUMS.txt`, and extract
every archive into one folder; the archives share the root folder `hicle_reproduction/`, which contains this folder's
files as well. Run the commands below inside that folder.

## Quick start

```bash
python3.12 -m venv venv && venv/bin/pip install -r requirements-analysis.txt
python3.12 -m venv venv_hicle && venv_hicle/bin/pip install -r requirements-hicle.txt
HICLE_PYTHON=$PWD/venv_hicle/bin/python PATH=$PWD/venv/bin:$PATH bash run_all.sh   # about 20 min on 16 cores
PATH=$PWD/venv/bin:$PATH python verify.py
```

`verify.py` compares the outputs with `reference/` (tables and figures of the article and its Supplementary Material)
and with `results_sha256.txt`. `pdftoppm` (poppler) is needed for the figure comparison.

## What `verify.py` checks

| Group | Check | Count |
|---|---|---|
| Analysis | `msf_20261120/regen_check/` equals the shipped `msf_20261120/regen_macro/` byte for byte | 11 files |
| Results | comparator evaluation and design analyses rewritten by the run keep their SHA-256 | 28 files |
| Tables | identical file, or identical sequence of numbers where wording was edited after generation | 23 tables; 5 literature or assembled tables listed as such |
| Figures | identical pixels after rendering at 50 dpi | 20 figures, including the graphical abstract |

A run in a clean folder with fresh environments passed every check and read no file outside the package.

## Layout

| Path | Content |
|---|---|
| `msf_20261120/` | analysis, table, and figure scripts; candidate predictions (`zoo*/`, `*/zoo*/`); comparator outputs (`out/`, `*/out/`); per-task results (`regen_macro/`, `extension_seed_deep_20261130/eval_macro/`, `ws/`); outer splits (`*/manifest/`) and inner folds (`*/folds*/`) |
| `msf_20261120/*/assets/` | per task: split indices, labels, and units only (feature values removed, see below) |
| `shared_c3_20261119/`, `con_c3_20261119/` | stored predictions of earlier fusion comparators read by the analysis |
| `panels/`, `msf_20261120/kts/data/mhealthc.npz`, `raw/occupancy/` | prepared panels and raw files of UCI Occupancy Detection and MHEALTH (CC BY 4.0), used by the example figures |
| `data/datasets.csv` | source, DOI or URL, version, round, protocol, and SHA-256 of all 35 prepared panels |
| `msf_20261120/audit/` | split-integrity audit of every outer split (`split_integrity.csv`, `reference_block.txt`, and the script that wrote them) and the plotted values of the example-series figure |
| `reference/` | tables and figures of the article for comparison |

Script and folder names partly follow the language of the working files (Indonesian): *tabel* = table, *gambar* =
figure, *teori* = theory, *rinci* = details, *biaya* = cost, *hasil* = results. The working name of the method in
archived result labels is TRACE-E; it denotes HiCLE.

## Order of `run_all.sh` and the article material it produces

| Step | Script | Output |
|---|---|---|
| Analysis | `regen_lokal.py`, `regen_lokal_rinci.py`, `regen_lokal_metrik.py`, `mekanisme.py`, `sensitivitas_kelas.py`, `teori_dekomposisi.py`, `teori_faktorial.py`, `ablasi_ci.py` | per-task scores, rule contrasts, decomposition terms, factorial, selection diagnostics, missing-class and metric sensitivities |
| Comparators | `extension_seed_deep_20261130/runner/build_eval_macro.py` | deep-network, recurrent, kernel, HIVE-COTE 2.0, seed, and tuning contrasts |
| Design analyses | `ws/analisis_mc.py`, `ws/biaya_akurasi.py`, `ws/sensitif_aturan.py` | Monte Carlo summary, cost–accuracy trade-off, committee-size and pool sensitivities |
| Tables | `daj_angka.py` | `tab_controls`, `tab_main`, `tab_deep` (numbers updated in the template tables) |
| | `tabel_utama.py` | `tab_rounds`, `tab_interaction`, `tab_decomposition`, `tab_fusion`, `tab_robust`, `tab_rules`, `tab_selection`, `tab_tuning`, `tab_eda_stats` |
| | `tabel_daj.py` | `tab_ablation`, `tab_kernel`, `tab_robust_summary` |
| | `tabel_teori.py` | `tab_decomposition_terms`, `tab_interaction_decomposition` |
| | `tabel_biaya.py`, `tabel_faktorial_per_dataset.py` | `tab_cost`, `tab_factorial_per_dataset` |
| | `ws/minoritas.py`, `ws/tabel_extra.py`, `ws/tabel_sensitif.py`, `ws/statistik.py` | `tab_minority`, `tab_sens_extra`, `tab_sens_rule`, `tab_stats` |
| Figures | `render_daj_visual.py` | `fig_decomp_ag_col`, `fig_landscape`, `tab_factorial_results` |
| | `render_daj_results.py` | `fig_forest_col`, `fig_selection`, `fig_waterfall_col` |
| | `render_daj_gainpath.py`, `render_daj_mc.py`, `render_daj_tradeoff.py` | `fig_gainpath_col`, `fig_mc_col` and `tab_mc`, `fig_tradeoff` |
| | `render_daj_factorial_design.py`, `render_daj_phases.py`, `render_daj_features.py` | `fig_factorial_design`, `fig_protocol`, `fig_features` |
| | `render_daj_scenarios.py`, `render_daj_split.py` | `fig_input_example`, `fig_split_example`, `fig_unit_example`, `fig_split` |
| | `render_gain_figures.py` | `fig_gain_autogluon`, `fig_gain_deep`, `fig_gain_summary` |
| | `gambar_graphical_abstract.py`, `render_window.py`, `build_dataset_examples.py` | graphical abstract, `fig_window_clear`, `fig_dataset_examples` |

Literature and assembled tables: `tab_gap_matrix`, `tab_related`, `tab_related_scientific` (literature), `tab_catch22`
(feature list), and `tab_datasets` (assembled from `data/datasets.csv` and the per-task gains in
`regen_macro/per_task.csv`).

## Exceptions and access restrictions

- **Prepared panels and feature values are not redistributed**, except for UCI Occupancy Detection and MHEALTH. Several
  sources set their own terms (UNSW-NB15, CICIDS2017, the Azure maintenance data on Kaggle, SCANIA Component X, and the
  eICU demo under ODbL). Feature assets therefore keep only split indices, labels, and units. `data/datasets.csv` gives
  each source, its DOI or URL, and the SHA-256 of each prepared panel. With a panel built from its source, `hicle`
  rebuilds the features; on six tasks from four rounds and both protocols, rebuilt features equalled the stored ones,
  and HiCLE run end to end on seven tasks reproduced the reported TEST macro-F1 to three decimals and the same five
  committee members.
- **`fig_dataset_examples`** is redrawn from `msf_20261120/audit/dataset_example_values.csv` (586 plotted values). Selecting those
  values again requires six panels, four of which are not redistributed (`build_dataset_examples.py` without
  `EDA_FROM_CSV=1`).
- **Retraining** every candidate and comparator from raw data is not part of `run_all.sh`. It needs the panels, the
  `hicle` package, AutoGluon 1.6.3 with TabPFN-3 on a GPU, and several CPU-days.
- Host names in archived metadata are replaced by labels: host-A (AMD Ryzen 9 9950X, used for the cost
  measurements), host-B, host-C, host-D, host-E, host-F (other workstations of the authors).

## Licences

Code: MIT (see the `hicle` repository). Panels in `panels/`, `raw/occupancy/`, and `msf_20261120/kts/data/`: CC BY 4.0
of their UCI sources (Candanedo 2016, Occupancy Detection, doi:10.24432/C5X01N; Banos et al. 2014, MHEALTH,
doi:10.24432/C5TW22).
