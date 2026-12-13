"""Gain figures of the article from the corrected results (fold correction and fold-local statistics): the gain renderers
(gambar_gain_v10, v11 and v14, the last two on top of gambar_gain_v7) are run unchanged except for their inputs,
regen_lokal/per_task.csv in place of versi_utama/per_task.csv and extension_seed_deep_20261130/eval_lokal in place of
eval. Patched copies are written to a temporary folder so that the original scripts stay as archived. No fit.
HICLE_REGEN and HICLE_EVAL (defaults regen_lokal, eval_lokal) select the result folders, so that the DAJ manuscript can
draw the same figures from regen_macro and eval_macro; DAJ_LABELS=1 renames the bagged AutoGluon comparator to
"grouped bagging", the name used in the DAJ manuscript.
Usage: python render_gain_figures.py <output folder>"""
import contextlib
import io
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / ".." / "outputs" / "figures"
REGEN = os.environ.get("HICLE_REGEN", "regen_lokal"); EVAL = os.environ.get("HICLE_EVAL", "eval_lokal")
SUB = [('Path(__file__).resolve().parent', f'Path("{ROOT}")'), ('"versi_utama" / "per_task.csv"', f'"{REGEN}" / "per_task.csv"'),
       ('"extension_seed_deep_20261130" / "eval"', f'"extension_seed_deep_20261130" / "{EVAL}"'), ('TRACE-E', 'HiCLE')]
if os.environ.get("DAJ_LABELS") == "1":
    SUB += [('"with blocked bagging"', '"with grouped bagging"'), ('"blocked bagging"', '"grouped bagging"'), ('"AutoGluon with blocked bagging"', '"AutoGluon with grouped bagging"')]

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        T = Path(tmp)
        for f in ("gambar_gain_v7.py", "gambar_gain_v10.py", "gambar_gain_v11.py", "gambar_gain_v14.py"):
            s = (ROOT / f).read_text()
            for a, b in SUB:
                s = s.replace(a, b)
            if f == "gambar_gain_v14.py":
                s = s.replace(f'(Path("{ROOT}") / "gambar_gain_v7.py")', f'(Path("{T}") / "gambar_gain_v7.py")')
            (T / f).write_text(s)
        for f, dst in (("gambar_gain_v10.py", OUT / "fig_gain_autogluon.pdf"), ("gambar_gain_v11.py", OUT / "fig_gain_deep.pdf"), ("gambar_gain_v14.py", OUT)):
            src = T / f; sys.argv = [str(src), str(dst)]
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(src.read_text(), str(src), "exec"), {"__file__": str(src), "__name__": "__main__"})
            print("rendered", dst)
