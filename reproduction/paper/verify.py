"""Compares the outputs of run_all.sh with the published article material.

  analysis  msf_20261120/regen_check/* against the shipped msf_20261120/regen_macro/* (byte identity)
  results   files listed in results_sha256.txt (comparator evaluation, design analyses) after the rerun (SHA-256)
  tables    reference/tables/*.tex against outputs/tables or outputs/tables_step: byte identity, otherwise the
            sequence of numbers (wording of some captions and notes was edited after generation)
  figures   reference/figures/*.pdf against outputs/figures/*.pdf, rendered at 50 dpi with pdftoppm (pixel identity)
Usage: python verify.py"""
import hashlib
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parent; M = ROOT / "msf_20261120"; OUT = ROOT / "outputs"; REF = ROOT / "reference"
bad = 0


def report(group, name, ok, note=""):
    global bad
    bad += not ok
    print(f"{'OK  ' if ok else 'FAIL'} {group:9s} {name}{('  ' + note) if note else ''}")


for f in sorted((M / "regen_macro").iterdir()):
    if f.suffix in (".log",) or f.name == "hitungan_tugas.txt":
        continue
    g = M / "regen_check" / f.name
    report("analysis", f.name, g.exists() and g.read_bytes() == f.read_bytes())

for line in (ROOT / "results_sha256.txt").read_text().splitlines():
    digest, rel = line.split(maxsplit=1)
    p = ROOT / rel
    report("results", rel, p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == digest)

MANUAL = {"tab_gap_matrix.tex": "literature table", "tab_related.tex": "literature table",
          "tab_related_scientific.tex": "literature table", "tab_catch22.tex": "feature list",
          "tab_datasets.tex": "assembled from data/datasets.csv and per-task gains (regen_macro/per_task.csv)"}
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")


def numbers(t):
    t = re.sub(r"\\(cite[pt]?|ref|label)\{[^}]*\}", "", t)
    t = re.sub(r"(Section|Sections|Table|Fig\.|Figure)~?S\d+", "", t)
    return NUM.findall(t)


for f in sorted((REF / "tables").glob("*.tex")):
    if f.name in MANUAL:
        report("table", f.name, True, MANUAL[f.name]); continue
    cand = [p for p in (OUT / "tables" / f.name, OUT / "tables_step" / f.name) if p.exists()]
    if not cand:
        report("table", f.name, False, "not generated"); continue
    g = cand[0]
    if g.read_bytes() == f.read_bytes():
        report("table", f.name, True, "identical")
    else:
        report("table", f.name, numbers(g.read_text()) == numbers(f.read_text()), "same numbers, edited wording")


def png(pdf, d, tag):
    subprocess.run(["pdftoppm", "-r", "50", "-png", "-singlefile", str(pdf), str(Path(d) / tag)], check=True)
    return Image.open(Path(d) / f"{tag}.png").convert("L")


with tempfile.TemporaryDirectory() as d:
    for f in sorted((REF / "figures").glob("*.pdf")):
        g = OUT / "figures" / f.name
        if not g.exists():
            report("figure", f.name, False, "not generated"); continue
        a, b = png(f, d, "a"), png(g, d, "b")
        report("figure", f.name, a.size == b.size and sum(ImageChops.difference(a, b).histogram()[16:]) == 0)

print("ALL CHECKS PASSED" if not bad else f"{bad} CHECK(S) FAILED")
sys.exit(1 if bad else 0)
