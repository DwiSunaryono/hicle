#!/bin/bash
# Regenerates every analysis result, table, and figure of the article from the stored candidate predictions.
# Usage: bash run_all.sh            (about 20 min on 16 cores; no model is trained)
# Then:  python verify.py           (compares the outputs with reference/ and with results_sha256.txt)
set -e
cd "$(dirname "$0")"
ROOT=$PWD; M=$ROOT/msf_20261120; OUT=$ROOT/outputs
export MPLBACKEND=Agg
export HICLE_PYTHON=${HICLE_PYTHON:-python}  # interpreter with requirements-hicle.txt (feature values of the example figure)
mkdir -p "$OUT/tables" "$OUT/tables_step" "$OUT/figures" "$OUT/logs"
cp "$M/templates/seed_tables/"*.tex "$OUT/tables/"
run() { local name=$1; shift; echo "== $name"; ( "$@" ) > "$OUT/logs/$name.log" 2>&1 || { echo "FAILED: $name (see outputs/logs/$name.log)"; exit 1; }; }

cd "$M"
# 1. Analysis from stored predictions into a fresh folder (compared with the shipped regen_macro by verify.py)
E="MODE=lokal HICLE_METRIK=macro HICLE_REGEN=regen_check HICLE_EVAL=eval_macro"
for s in regen_lokal regen_lokal_rinci regen_lokal_metrik mekanisme sensitivitas_kelas teori_dekomposisi teori_faktorial ablasi_ci; do
  run "analysis_$s" env $E python $s.py
done
# 2. Comparator evaluation and design analyses (rewritten in place; checked against results_sha256.txt)
run eval_macro bash -c "cd extension_seed_deep_20261130/runner && python build_eval_macro.py"
for s in analisis_mc biaya_akurasi sensitif_aturan; do run "ws_$s" python ws/$s.py; done
# 3. Tables
run tables_numbers python daj_angka.py
run tables_main env HICLE_REGEN=regen_macro HICLE_EVAL=eval_macro HICLE_METRIK=macro TABEL_OUT="$OUT/tables_step" python tabel_utama.py
run tables_daj env TABEL_OUT="$OUT/tables_step" python tabel_daj.py
run tables_theory env HICLE_REGEN=regen_macro TABEL_OUT="$OUT/tables_step" python tabel_teori.py
for s in tabel_biaya tabel_faktorial_per_dataset; do run "tables_$s" python $s.py; done
for s in minoritas tabel_extra tabel_sensitif statistik; do run "tables_$s" python ws/$s.py; done
# 4. Figures
run fig_visual python render_daj_visual.py "$OUT/figures"
for s in factorial_design features gainpath mc phases results scenarios split tradeoff; do run "fig_$s" python render_daj_$s.py; done
run fig_graphical_abstract python gambar_graphical_abstract.py "$OUT/figures"
run fig_gain env HICLE_REGEN=regen_macro HICLE_EVAL=eval_macro DAJ_LABELS=1 python render_gain_figures.py "$OUT/figures"
run fig_window python render_window.py
run fig_dataset_examples env EDA_FROM_CSV=1 python build_dataset_examples.py
echo "done: outputs/"
