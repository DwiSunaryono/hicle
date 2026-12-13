"""Factorial results on new units in two plain views. Left: realized gain from adding long, joint, and unit-normalized
scales (committee from 28 candidates minus committee from 7 short-context candidates) under each validation scheme
and round, with 95% intervals. Right: the gap Gamma between both schemes, stacked as a selection term and an
aggregation term per round; a tick marks a term whose interval excludes zero with Wilcoxon p < 0.05.
Every value is read from tables/tab_factorial_results.tex and tables/tab_interaction_decomposition.tex.
Usage: python render_daj_gainpath.py"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.transforms  # noqa: E402,F401

ROOT = Path(__file__).resolve().parent
TAB = ROOT / '../outputs/tables'
OUT = ROOT / '../outputs/figures'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'mathtext.fontset': 'cm', 'font.size': 7})
ink = '#24374b'; soft = '#5b6670'; grid = '#e3e7eb'
c_rand = '#b5655a'; c_unit = '#3f7fae'; c_sel = '#9a7fb0'; c_agg = '#5f9e78'
NUM = r'[+\-−]?\d+\.\d+'
f = lambda x: float(x.replace('−', '-'))  # noqa: E731
fm = lambda x: f'{x:+.2f}'.replace('-', '−')  # noqa: E731


def rows(name):
    txt = (TAB / name).read_text()
    return [[c.strip() for c in ln.rstrip('\\ ').split('&')] for ln in txt.splitlines() if '&' in ln]


# realized gain and its interval per scheme and round
R = rows('tab_factorial_results.tex')
i_T = next(i for i, r in enumerate(R) if r[0].startswith('Realized'))
T, Tci = R[i_T], R[i_T + 1]
gain = {}
for rd, (jr, ju) in (('Development', (1, 2)), ('Retest', (5, 6))):
    for sch, j in (('random-row', jr), ('unit-withholding', ju)):
        lo, hi = [f(x) for x in re.findall(NUM, Tci[j])]
        gain[(rd, sch)] = (f(re.findall(NUM, T[j])[0]), lo, hi)
# gap and its two terms per round
terms = {}
for r, rd in zip([r for r in rows('tab_interaction_decomposition.tex') if r[0].startswith('Splits')], ('Development', 'Retest')):
    g = [f(x) for x in re.findall(NUM, r[1])]; s = [f(x) for x in re.findall(NUM, r[2])]; a = [f(x) for x in re.findall(NUM, r[3])]
    ps, pa = float(re.findall(r'p=([\d.]+)', r[2])[0]), float(re.findall(r'p=([\d.]+)', r[3])[0])
    terms[rd] = dict(G=g, S=s[0], A=a[0], s_ok=s[1] > 0 and ps < .05, a_ok=a[1] > 0 and pa < .05)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 1.95), gridspec_kw=dict(width_ratios=[1.1, 1], wspace=.5))
fig.subplots_adjust(left=.235, right=.975, top=.95, bottom=.24)
# left: realized gain
ylab, ypos = [], []
for k, (rd, sch) in enumerate([('Development', 'random-row'), ('Development', 'unit-withholding'), ('Retest', 'random-row'), ('Retest', 'unit-withholding')]):
    y = 3.6 - k - (.4 if rd == 'Retest' else 0); m, lo, hi = gain[(rd, sch)]; col = c_rand if sch == 'random-row' else c_unit
    a1.barh(y, m, height=.6, color=col, alpha=.85, lw=0); a1.plot([lo, hi], [y, y], color=ink, lw=.8)
    a1.text(max(hi, 0) + .15, y, fm(m), va='center', fontsize=6.6, color=ink, fontweight='bold')
    ylab.append(f'{rd}, {sch} folds'); ypos.append(y)
a1.set_yticks(ypos, ylab, fontsize=6.1); a1.axvline(0, color='#9aa3ab', lw=.7)
a1.set_xlim(-4.2, 5.2); a1.set_xlabel('realized gain from adding three scales\n(macro-F1 points, mean over datasets)', fontsize=6.4)
a1.spines[['top', 'right', 'left']].set_visible(False); a1.tick_params(axis='y', length=0); a1.xaxis.grid(True, color=grid, lw=.5); a1.set_axisbelow(True)
# right: gap split into selection and aggregation terms
for k, rd in enumerate(('Development', 'Retest')):
    t = terms[rd]; y = 1 - k
    a2.barh(y, t['S'], height=.5, color=c_sel, alpha=.85, lw=0)
    a2.barh(y, t['A'], left=t['S'], height=.5, color=c_agg, alpha=.85, lw=0)
    if t['s_ok']:
        a2.text(t['S'] / 2, y, '✓', ha='center', va='center', fontsize=7, color='white', fontweight='bold')
    if t['a_ok']:
        a2.text(t['S'] + t['A'] / 2, y, '✓', ha='center', va='center', fontsize=7, color='white', fontweight='bold')
    a2.text(t['S'] + t['A'] + .12, y, f"Γ {fm(t['G'][0])}", va='center', fontsize=6.6, color=ink, fontweight='bold')
    a2.text(0, y - .4, f"{t['S']:.2f} + {t['A']:.2f}", va='center', fontsize=5.8, color=soft)
a2.set_yticks([1, 0], ['Development', 'Retest'], fontsize=6.4); a2.set_ylim(-.7, 1.9); a2.set_xlim(0, 4.6)
from matplotlib.patches import Patch
a2.legend(handles=[Patch(fc=c_sel, alpha=.85, label='selection term'), Patch(fc=c_agg, alpha=.85, label='aggregation term')], loc='upper right',
          ncol=2, fontsize=6, frameon=False, handlelength=1.2, borderaxespad=0, bbox_to_anchor=(1, 1.04))
a2.set_xlabel('gap Γ = selection term + aggregation term\n(macro-F1 points)', fontsize=6.4)
a2.spines[['top', 'right', 'left']].set_visible(False); a2.tick_params(axis='y', length=0); a2.xaxis.grid(True, color=grid, lw=.5); a2.set_axisbelow(True)
for ext in ('pdf', 'png'):
    fig.savefig(OUT / f'fig_gainpath.{ext}', dpi=240, facecolor='white')
print(gain); print(terms)

# column-width version: both views stacked, for a figure that sits beside the decomposition
fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.45, 2.85), gridspec_kw=dict(height_ratios=[4, 2.3], hspace=1.0))
fig.subplots_adjust(left=.36, right=.97, top=.97, bottom=.15)
ylab, ypos = [], []
for k, (rd, sch) in enumerate([('Development', 'random-row'), ('Development', 'unit-withholding'), ('Retest', 'random-row'), ('Retest', 'unit-withholding')]):
    y = 3.6 - k - (.4 if rd == 'Retest' else 0); m, lo, hi = gain[(rd, sch)]; col = c_rand if sch == 'random-row' else c_unit
    a1.barh(y, m, height=.6, color=col, alpha=.85, lw=0); a1.plot([lo, hi], [y, y], color=ink, lw=.8)
    a1.text(max(hi, 0) + .15, y, fm(m), va='center', fontsize=6.2, color=ink, fontweight='bold')
    ylab.append(f'{sch} folds'); ypos.append(y)
for rd, yc in (('Development', 3.1), ('Retest', .7)):
    a1.text(.03, yc, rd, transform=matplotlib.transforms.blended_transform_factory(fig.transFigure, a1.transData), rotation=90, ha='left', va='center', fontsize=5.9, color=soft)
a1.set_yticks(ypos, ylab, fontsize=5.9); a1.axvline(0, color='#9aa3ab', lw=.7)
a1.set_xlim(-4.2, 5.6); a1.set_ylim(-.45, 4.2); a1.set_xlabel('realized gain from adding three scales\n(macro-F1 points, mean over datasets)', fontsize=6.0)
a1.tick_params(axis='x', labelsize=6)
a1.spines[['top', 'right', 'left']].set_visible(False); a1.tick_params(axis='y', length=0); a1.xaxis.grid(True, color=grid, lw=.5); a1.set_axisbelow(True)
for k, rd in enumerate(('Development', 'Retest')):
    t = terms[rd]; y = 1 - k
    a2.barh(y, t['S'], height=.5, color=c_sel, alpha=.85, lw=0)
    a2.barh(y, t['A'], left=t['S'], height=.5, color=c_agg, alpha=.85, lw=0)
    if t['s_ok']:
        a2.text(t['S'] / 2, y, '✓', ha='center', va='center', fontsize=7, color='white', fontweight='bold')
    if t['a_ok']:
        a2.text(t['S'] + t['A'] / 2, y, '✓', ha='center', va='center', fontsize=7, color='white', fontweight='bold')
    a2.text(t['S'] + t['A'] + .12, y, f"Γ {fm(t['G'][0])}", va='center', fontsize=6.2, color=ink, fontweight='bold')
    a2.text(0, y - .42, f"{t['S']:.2f} + {t['A']:.2f}", va='center', fontsize=5.5, color=soft)
a2.set_yticks([]); a2.set_ylim(-.75, 1.95); a2.set_xlim(0, 4.6)
p1, p2 = a1.get_position(), a2.get_position(); x0 = .03  # left edge shared with the rotated group labels above
a2.set_position([.215, p2.y0, p1.x1 - .215, p2.height])
from matplotlib.transforms import blended_transform_factory as _bt
for y, rd in ((1, 'Development'), (0, 'Retest')):
    a2.text(x0, y, rd, transform=_bt(fig.transFigure, a2.transData), ha='left', va='center', fontsize=5.9, color=ink)
a2.legend(handles=[Patch(fc=c_sel, alpha=.85, label='selection term'), Patch(fc=c_agg, alpha=.85, label='aggregation term')], loc='upper right',
          ncol=2, fontsize=5.6, frameon=False, handlelength=1.2, borderaxespad=0, bbox_to_anchor=(1, 1.12))
a2.set_xlabel('gap Γ = selection term + aggregation term\n(macro-F1 points)', fontsize=6.0)
a2.tick_params(axis='x', labelsize=6)
a2.spines[['top', 'right', 'left']].set_visible(False); a2.tick_params(axis='y', length=0); a2.xaxis.grid(True, color=grid, lw=.5); a2.set_axisbelow(True)
for ext in ('pdf', 'png'):
    fig.savefig(OUT / f'fig_gainpath_col.{ext}', dpi=240, facecolor='white')
