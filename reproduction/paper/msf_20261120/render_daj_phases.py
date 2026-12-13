"""HiCLE procedure in three phases, with the notation of Sections 3.1 and 3.5 (Eqs. featuremap, oof, rule).

Phase 1 builds the 4 x 7 candidate grid C = S x L; Phase 2 scores every candidate on pooled out-of-fold rows inside
TRAIN; Phase 3 keeps the five best and fits them once more on all TRAIN rows (no TEST row), and only then are
TEST rows, held out since the outer split, predicted once with the averaged probabilities. Data splits are
shown in Fig. 3, so this figure carries no split diagram. The highlighted committee is the one chosen on
Occupancy detection, split 0 (ws/hasil/W0/occupancy_o0.json), so that the example is a real selection.
"""
from pathlib import Path
import json
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/trace_e_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

ROOT = Path(__file__).resolve().parent
OUT = ROOT / '../outputs/figures'
EX = json.loads((ROOT / 'ws/hasil/W0/occupancy_o0.json').read_text())

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'pdf.fonttype': 42, 'mathtext.fontset': 'dejavusans'})
ink = '#24374b'; soft = '#5b6670'
phase = ['#EAF3FB', '#EEF6F0', '#F3EEF8']; edge = ['#7fa3c4', '#86ac75', '#9975ac']
cell = '#c9d6e2'; pick = '#9975ac'; test = '#8a77a8'
SC = ['short', 'long', 'joint', 'shortu']; SC_LAB = ['short', 'long', 'joint', 'unit-norm.']
LE = ['hgb', 'hgbw', 'lgb', 'lgbw', 'et', 'rfw', 'lrw']; LE_LAB = ['HGB', 'HGBw', 'LGB', 'LGBw', 'ET', 'RFw', 'LRw']

fig = plt.figure(figsize=(7.2, 2.95)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 14.4); ax.set_ylim(0, 5.9); ax.axis('off')
X0 = [0.32, 5.04, 9.76]; WD = 4.4; B0, BH = 1.9, 3.45      # phase boxes: bottom and height
red = '#b5655a'; TOP = B0 + BH


def panel(k, title):
    ax.add_patch(FancyBboxPatch((X0[k], B0), WD, BH, boxstyle='round,pad=0.02,rounding_size=0.1', fc=phase[k], ec=edge[k], lw=.9))
    ax.text(X0[k] + .15, TOP - .2, title, fontsize=7.4, fontweight='bold', color=ink, va='center')


def grid(k, y0, chosen=(), faded=False, size=.27):
    """4 x 7 candidate grid: rows = scales, columns = learners."""
    x0 = X0[k] + 1.0
    for r, s in enumerate(SC):
        ax.text(x0 - .08, y0 - r * size - size / 2, SC_LAB[r], ha='right', va='center', fontsize=5.4, color=soft)
        for c, l in enumerate(LE):
            on = f'{s}_{l}' in chosen
            ax.add_patch(Rectangle((x0 + c * size, y0 - (r + 1) * size), size * .9, size * .9,
                                   fc=pick if on else cell, alpha=.45 if faded and not on else 1, lw=0))
    for c, l in enumerate(LE_LAB):
        ax.text(x0 + c * size + size * .45, y0 + .06, l, ha='center', va='bottom', fontsize=4.6, color=soft, rotation=90)


def lines(k, y, items, size=6.0, gap=.27):
    for j, t in enumerate(items):
        ax.text(X0[k] + .16, y - j * gap, t, fontsize=size, color=ink, va='top')


def arrow(p1, p2, color=ink, ls='-'):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle='-|>', mutation_scale=9, color=color, lw=.8, linestyle=ls))


# ---------- TRAIN frame around the three phases
ax.add_patch(FancyBboxPatch((.12, B0 - .12), 14.16, BH + .5, boxstyle='round,pad=0.02,rounding_size=0.12', fc='none', ec=ink, lw=.7))
ax.text(.24, TOP + .2, r'TRAIN rows $\mathcal{T}$: learner fits, validation scores, and committee selection', fontsize=6.4, color=ink, fontweight='bold', va='center')
LY = TOP - .45; GY = TOP - 1.72; EY = B0 + .42

panel(0, 'Phase 1: candidates')
lines(0, LY, [r'features $z_i^{(a)}=\phi_a(\mathcal{H}_i;\theta)$ of unit history $\mathcal{H}_i$',
              r'scales $a\in\mathcal{S}$: six feature groups (Section 3.4)',
              r'learners $l\in\mathcal{L}$ with fixed settings'])
grid(0, GY)
lines(0, EY, [r'$c=(a,l)\in\mathcal{C}=\mathcal{S}\times\mathcal{L}$,  $|\mathcal{C}|=4\times 7=28$'])

panel(1, 'Phase 2: inner validation')
lines(1, LY, [r'folds $k$: fit rows $I_k$, validation rows $V_k$ (Fig. 3)',
              r'new unit: unit groups; new period: later blocks',
              r'fit $f_{c,k}$ on $I_k$ for every $c\in\mathcal{C}$'])
grid(1, GY)
lines(1, EY, [r'$s_{\mathrm{OOF}}(c)$ = macro-F1 of $c$ on pooled $\Omega=\cup_k V_k$'])

panel(2, 'Phase 3: committee')
lines(2, LY, [r'$\mathcal{A}=\mathrm{arg\,top5}_{c\in\mathcal{C}}\ s_{\mathrm{OOF}}(c)$',
              r'final fit of each $c\in\mathcal{A}$ on all rows of $\mathcal{T}$',
              r'example: Occupancy detection, split 0'])
grid(2, GY, chosen=set(EX['members']), faded=True)
lines(2, EY, [r'committee $K_\pi(P)$: five fitted members'])
MY = GY - .55
arrow((X0[0] + WD + .03, MY), (X0[1] - .03, MY)); arrow((X0[1] + WD + .03, MY), (X0[2] - .03, MY))

# ---------- information boundary and TEST lane
ax.plot([.12, 14.28], [1.55, 1.55], color=red, lw=1.0, ls=(0, (4, 3)))
ax.text(7.2, 1.55, 'information boundary: TEST rows never enter Phases 1–3', ha='center', va='center', fontsize=6.0, color=red,
        bbox=dict(fc='white', ec='none', pad=1))
ax.add_patch(FancyBboxPatch((.12, .42), 14.16, .95, boxstyle='round,pad=0.02,rounding_size=0.1', fc='#f7f3f9', ec=test, lw=.9))
ax.text(.24, 1.3, r'TEST rows $\mathcal{E}$: prediction and final evaluation only', fontsize=6.6, color=test, fontweight='bold', va='top')
boxes = [(.3, 'Outer split, before Phase 1', r'TEST $\mathcal{E}$ held out, labels sealed (Fig. 3)'),
         (5.04, 'Features of TEST rows', r'own-unit history up to $i$; statistics fitted before'),
         (9.76, 'Prediction, once', r'$\hat{p}=(1/5)\,\Sigma_{c\in\mathcal{A}}\,\hat{p}_c$; labels score $T(K_\pi(P))$')]
for x, t, l in boxes:
    ax.add_patch(FancyBboxPatch((x, .5), WD, .52, boxstyle='round,pad=0.02,rounding_size=0.06', fc='white', ec=test, lw=.7))
    ax.text(x + .12, .97, t, fontsize=6.0, color=test, fontweight='bold', va='top')
    ax.text(x + .12, .73, l, fontsize=5.7, color=ink, va='top')
arrow((X0[0] + WD + .03, .76), (X0[1] - .03, .76), test); arrow((X0[1] + WD + .03, .76), (X0[2] - .03, .76), test)
arrow((X0[2] + WD / 2, B0), (X0[2] + WD / 2, 1.04), ink)

ax.add_patch(Rectangle((.3, .1), .3, .18, fc=cell, lw=0)); ax.text(.68, .19, 'candidate', fontsize=5.8, color=ink, va='center')
ax.add_patch(Rectangle((1.9, .1), .3, .18, fc=pick, lw=0)); ax.text(2.28, .19, r'committee member ($c\in\mathcal{A}$)', fontsize=5.8, color=ink, va='center')

for ext in ('pdf', 'png'):
    fig.savefig(OUT / f'fig_protocol.{ext}', dpi=240, facecolor='white')
print(EX['members'])
