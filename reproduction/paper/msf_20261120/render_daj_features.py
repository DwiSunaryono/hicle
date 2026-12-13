"""Feature-extraction figure of HiCLE (Section 3.4).

(a) Flowchart: rows of one unit up to decision row l, the six numbered feature groups with their symbols, equations,
    history, and counts, and the four context scales they form, with feature counts for any dataset and for
    Occupancy detection (M = 5 channels, M_o = 3 operating-condition columns).
(b) Values of each group around the decision row of Fig. 1 (Occupancy detection, split 0), computed with the hicle
    package fitted on TRAIN rows (cross-channel standardization) and reference rows (catch22 input); shaded spans
    mark the history each group reads at row i.
Output figures/fig_features.pdf and .png, audit fig_features_audit.json.
"""
from pathlib import Path
import os, sys, json
os.environ.setdefault('MPLCONFIGDIR', '/tmp/trace_e_mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent

OUT = ROOT / '../outputs/figures'
OCC = Path(str(Path(__file__).resolve().parents[1]) + '/panels/occupancy.npz')
OCC_M = ROOT.parent / 'shared_c3_20261119/assets/occupancy_o0.fca476b4053d0374.npz'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'pdf.fonttype': 42, 'mathtext.fontset': 'dejavusans',
                     'axes.edgecolor': '#8a949e', 'axes.linewidth': .6, 'xtick.color': '#4a5561',
                     'ytick.color': '#4a5561', 'axes.labelcolor': '#24374b'})
ink = '#24374b'; soft = '#5b6670'; line = '#3f5f7a'
c_row = '#8fa3b5'; c_short = '#d39a55'; c_state = '#c9a46a'; c_long = '#5f8fb8'; c_unit = '#6fa27f'
GC = {1: c_row, 2: c_row, 3: c_short, 4: c_state, 5: c_long, 6: c_unit}

# ---------------- data: same decision row as Fig. 1
z = np.load(OCC, allow_pickle=True); m = np.load(OCC_M)
X, G, unit, order, minute, y = z['X'].astype(float), z['G'].astype(float), z['unit'], z['order'], z['time'], z['y']
ref, tr = m['reference'], m['train']
M, Mo = X.shape[1], G.shape[1]
aud = json.loads((OUT / 'fig_scenarios_audit.json').read_text()) if (OUT / 'fig_scenarios_audit.json').exists() else {}
import pandas as pd  # noqa: E402
OCC_RAW = Path(str(Path(__file__).resolve().parents[1]) + '/raw/occupancy')
D = pd.concat([pd.read_csv(OCC_RAW / n) for n in ('datatest.txt', 'datatraining.txt', 'datatest2.txt')])
t0 = pd.to_datetime(D.date).dt.round('1min').min(); stamp = t0 + pd.to_timedelta(minute, unit='min')
start = stamp[tr.min()].normalize() + pd.Timedelta(days=1)
while True:  # same excerpt rule as Fig. 1
    end = start + pd.Timedelta(days=3); ix = np.flatnonzero((stamp >= start) & (stamp < end))
    if np.diff(minute[ix]).max() <= 30 and stamp[ix[0]] - start <= pd.Timedelta(minutes=30):
        break
    start += pd.Timedelta(days=1)
first1 = ix[np.flatnonzero(y[ix] == 1)[0]]; dec = int(np.flatnonzero(minute == minute[first1] + 45)[0])
win = np.flatnonzero((minute >= minute[dec] - 200) & (minute <= minute[dec] + 30)); rel = minute[win] - minute[dec]

import subprocess  # noqa: E402
np.savez('/tmp/trace_e_mpl/fig_features_win.npz', win=win)
subprocess.run([os.environ.get('HICLE_PYTHON', sys.executable), str(ROOT / 'render_daj_features_data.py'),
                '/tmp/trace_e_mpl/fig_features_win.npz'], check=True)
dd = np.load(ROOT / 'fig_features_data.npz'); L = 2
F = {1: dd['f1'], 2: dd['f2'], 3: (dd['f3a'], dd['f3b']), 4: dd['f4'], 5: dd['f5'], 6: dd['f6']}
c3 = np.zeros((1, int(dd['c3_width'])))

# ---------------- figure
fig = plt.figure(figsize=(7.2, 6.3))
axf = fig.add_axes([0, .45, 1, .525]); axf.set_xlim(0, 100); axf.set_ylim(7.0, 60); axf.axis('off')


def rbox(x, y, w, h, fc='white', ec=line, lw=.7, r=.6):
    axf.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw))


def harrow(x1, x2, y, color=line, lw=.7):
    axf.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle='-|>', mutation_scale=6, color=color, lw=lw, shrinkA=0, shrinkB=0))


CHK = '✓'
# input
rbox(0.4, 25, 9.6, 20, fc='#f2f4f6')
axf.text(5.2, 42.6, 'Input', ha='center', fontsize=6.3, color=ink, fontweight='bold')
axf.text(5.2, 34.4, 'rows $j\\leq\\ell$\nof unit $u$\n\nchannels\n$x_{u,j}\\in\\mathbb{R}^{M}$\n\noperating\nconditions\n$o_{u,j}\\in\\mathbb{R}^{M_{\\mathrm{o}}}$',
         ha='center', va='center', fontsize=5.5, color=ink, linespacing=1.2)
axf.text(5.2, 19.6, 'Example:\nOccupancy,\n$M=5$, $M_{\\mathrm{o}}=3$', ha='center', fontsize=5.0, color=ink, fontweight='bold', linespacing=1.1)
gx, rh = 12.6, 6.1
cX = {'grp': gx + 1.9, 'val': gx + 15.2, 'his': gx + 33.4, 'cnt': gx + 43.4, 'ex': gx + 49.0,
      'S': gx + 55.6, 'L': gx + 62.4, 'J': gx + 69.2, 'U': gx + 76.0}
gw = 79.2
hy = 56.6
for key, h in (('grp', 'Feature group'), ('val', 'Computed values'), ('his', 'History read'), ('cnt', 'Count'),
               ('ex', 'Example:\nOccupancy'), ('S', 'Short'), ('L', 'Long'), ('J', 'Joint'), ('U', 'Unit-\nnorm.')):
    axf.text(cX[key], hy if '\n' not in h else hy - .6, h, fontsize=5.4, color=soft, fontweight='bold', linespacing=1.05,
             ha='left' if key in ('grp', 'val', 'his') else 'center', va='center')
axf.text((cX['S'] + cX['U']) / 2, hy + 2.6, 'used by context scale $\\boldsymbol{z}^{(a)}$', fontsize=5.3, color=soft, ha='center', va='center')
axf.plot([cX['S'] - 2.2, cX['U'] + 2.2], [hy + 1.6, hy + 1.6], color='#c3cad1', lw=.5)
axf.plot([gx, gx + gw], [hy - 2.4, hy - 2.4], color='#c3cad1', lw=.6)
groups = [(1, 'Raw values', '$\\boldsymbol{r}_{u,\\ell}$, Eq. (10)', 'value of each channel and\noperating-condition column', 'current row', '$M+M_{\\mathrm{o}}$', 8, '', 'SLJU'),
          (2, 'Cross-channel', '$\\boldsymbol{\\xi}_{u,\\ell}$, Eq. (11)', 'max, mean, SD, median, second\nlargest, max$-$median, min of $\\tilde x$', 'current row', '7', 7, 'stats: fold TRAIN', 'SJU'),
          (3, 'Rolling context', '$\\boldsymbol{\\eta}_{v,\\ell}$, Eq. (12)', 'mean, SD, change of each\nchannel and summary', '$w_{\\mathrm{r}}=5$ rows', '$3(M+7)$', 36, '', 'SJU'),
          (4, 'State', '$\\boldsymbol{\\psi}^{(w)}_{u,\\ell}$, Eq. (13)', 'mean, SD, max of $|\\rho_{jk}|$;\neigenvalue ratio, per window', '$w=5, 20, 80$ rows', '12', 12, '', 'SLJU'),
          (5, 'catch22', '$\\boldsymbol{\\gamma}_{u,\\ell,j}$, Eq. (14)', '22 statistics per channel:\ndistribution, autocorrelation, ...', '$w_{\\mathrm{h}}=160$ rows', '$22M$', 110, 'stats: reference', 'LJ'),
          (6, 'Unit-relative', '$\\boldsymbol{\\nu}_{u,\\ell}$, Eq. (15)', 'deviation from unit mean and\nbaseline; cumulative $z$-score', 'unit rows up to $\\ell$', '$3M$', 15, '', 'U')]
ys = [50.6 - k * (rh + .9) for k in range(6)]
bus = 11.3
axf.plot([10.0, bus], [35, 35], color=line, lw=.7); axf.plot([bus, bus], [ys[-1], ys[0]], color=line, lw=.7)
scol = {'S': c_short, 'L': c_long, 'J': '#7f8fa8', 'U': c_unit}
for (k, name, sym, val, hist, cnt, occ, src, use), yy in zip(groups, ys):
    rbox(gx, yy - rh / 2, gw, rh, ec='#c3cad1', lw=.6)
    axf.add_patch(FancyBboxPatch((gx, yy - rh / 2), 1.0, rh, boxstyle='square,pad=0', fc=GC[k], ec='none'))
    harrow(bus, gx, yy)
    axf.text(cX['grp'], yy + 1.3, f'({k}) {name}', fontsize=5.8, color=ink, fontweight='bold', va='center')
    axf.text(cX['grp'], yy - 1.4, sym, fontsize=5.4, color=ink, va='center')
    axf.text(cX['val'], yy, val, fontsize=5.1, color=ink, va='center', linespacing=1.15)
    axf.text(cX['his'], yy + (1.2 if src else 0), hist, fontsize=5.1, color=ink, va='center')
    if src:
        axf.text(cX['his'], yy - 1.4, src, fontsize=4.7, color=soft, va='center')
    axf.text(cX['cnt'], yy, cnt, fontsize=5.5, color=ink, va='center', ha='center')
    axf.text(cX['ex'], yy, str(occ), fontsize=5.8, color=ink, va='center', ha='center', fontweight='bold')
    for s in 'SLJU':
        axf.text(cX[s], yy, CHK if s in use else '–', fontsize=7 if s in use else 5.5,
                 color=scol[s] if s in use else '#b3bcc4', va='center', ha='center', fontweight='bold')
# totals: sum of checked counts
ty = ys[-1] - rh / 2 - 2.6
axf.plot([gx, gx + gw], [ty + 1.5, ty + 1.5], color=ink, lw=.6)
axf.text(cX['grp'], ty - .2, 'Features per scale = sum of counts with ' + CHK, fontsize=5.4, color=ink, va='center', fontweight='bold')
tot = {'S': ('$4M{+}M_{\\mathrm{o}}{+}40$', 63), 'L': ('$23M{+}M_{\\mathrm{o}}{+}12$', 130),
       'J': ('$26M{+}M_{\\mathrm{o}}{+}40$', 173), 'U': ('$7M{+}M_{\\mathrm{o}}{+}40$', 78)}
for s, (frm, occ) in tot.items():
    axf.text(cX[s], ty - .2, frm, fontsize=4.9, color=ink, va='center', ha='center')
    axf.text(cX[s], ty - 3.0, str(occ), fontsize=5.8, color=ink, va='center', ha='center', fontweight='bold')
axf.text(cX['grp'], ty - 3.0, 'Example: Occupancy', fontsize=5.4, color=ink, va='center', fontweight='bold')
# phase 1
px = gx + gw + 2.2
axf.plot([gx + gw, px - .6], [35, 35], color=line, lw=.7)
harrow(px - .6, px + .2, 35)
rbox(px + .2, 26, 99.7 - px - .2, 18, fc='#f2f4f6')
axf.text((px + 99.8) / 2, 35, 'Phase 1\ncandi-\ndates\n$c=(a,l)$\n\nSec.\n3.6', ha='center', va='center', fontsize=5.0, color=ink, linespacing=1.2)
fig.text(.008, .99, '(a) Six feature groups and four context scales', fontsize=7.2, color=ink, fontweight='bold', va='top')

# ---------------- panel (b)
spans = {1: (0, 0), 2: (0, 0), 3: (-5, -1), 4: (-20, -1), 5: (-160, 0), 6: (-200, 0)}
labels = {1: '(1) Light, raw (lux)', 2: '(2) max $-$ median of $\\tilde x$', 3: '(3) Light, rolling\nmean and SD (lux)',
          4: '(4) eigenvalue ratio,\n$w=20$', 5: '(5) catch22: first $1/e$\nACF crossing, light', 6: '(6) Light, cumulative\n$z$-score'}
gs = fig.add_gridspec(6, 1, left=.19, right=.97, bottom=.062, top=.392, hspace=.22)
for r, k in enumerate(range(1, 7)):
    ax = fig.add_subplot(gs[r])
    a, b = spans[k]
    if a < b:
        ax.axvspan(a, b, color=GC[k], alpha=.18, lw=0)
    if k == 3:
        ax.plot(rel, F[3][0], color=c_short, lw=.9, label='mean'); ax.plot(rel, F[3][1], color='#9a6a35', lw=.8, ls=(0, (3, 1.5)), label='SD')
        ax.legend(fontsize=5.2, frameon=False, loc='upper left', ncol=2, handlelength=1.6)
    else:
        ax.plot(rel, F[k], color={1: line, 2: line, 4: '#a07d40', 5: c_long, 6: '#4f8a5f'}[k], lw=.9)
    ax.axvline(0, color=ink, lw=.7, ls=(0, (3, 2)))
    ax.set_xlim(-200, 30); ax.tick_params(labelsize=5.6, length=2)
    ax.set_ylabel(labels[k], fontsize=5.6, rotation=0, ha='right', va='center', labelpad=4)
    ax.spines[['top', 'right']].set_visible(False); ax.grid(axis='y', color='#e3e7eb', lw=.4)
    if r < 5:
        ax.tick_params(labelbottom=False)
    ax.locator_params(axis='y', nbins=3)
ax.set_xlabel(f'Minutes relative to decision row $i$ ({stamp[dec]:%a %H:%M}, $y_i=1$), as in Fig. 1', fontsize=6.2)
fig.text(.008, .428, '(b) Values of each group around decision row $i$ of Fig. 1 (Occupancy detection, split 0); shading marks rows read', fontsize=7.2, color=ink, fontweight='bold', va='top')
for ext in ('pdf', 'png'):
    fig.savefig(OUT / f'fig_features.{ext}', dpi=240, facecolor='white')
(OUT / 'fig_features_audit.json').write_text(json.dumps(dict(
    decision_time=str(stamp[dec]), decision_row=dec, M=M, M_o=Mo, light_channel=L,
    columns=dict(raw=L, cross_max_minus_median=M + Mo + 5, roll_mean=M + Mo + 7 + L, roll_sd=M + Mo + 7 + M + L,
                 state_ratio_w20=7, catch22_f1ecac_light=L * 22 + 2, unit_z_light=2 * M + L),
    c3_width=int(c3.shape[1]), expected_c3=int(M + Mo + 7 + 3 * M + 21)), indent=1))
print('ok')
