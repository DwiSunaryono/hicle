"""Outer split and inner folds of split 0 for the two deployment scenarios.

(a) New period: Occupancy detection (UCI), the room of Fig. 1, on a time axis: reference block, TRAIN,
    a purge gap, TEST, and the two forward inner folds with their purge before each validation block.
(b) New unit: MHEALTH, one bar per person: reference, TRAIN in three unit groups, TEST, and the
    three group folds.
Every count is read from the split-0 manifests and the inner folds actually used (folds_v3).
"""
from pathlib import Path
import os, json
os.environ.setdefault('MPLCONFIGDIR', '/tmp/trace_e_mpl')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch, Rectangle

ROOT = Path(__file__).resolve().parent
OUT = ROOT / '../outputs/figures'
OCC = Path(str(Path(__file__).resolve().parents[1]) + '/panels/occupancy.npz')
OCC_RAW = Path(str(Path(__file__).resolve().parents[1]) + '/raw/occupancy')
OCC_M = ROOT.parent / 'shared_c3_20261119/assets/occupancy_o0.fca476b4053d0374.npz'
OCC_F = ROOT / 'folds_v3/occupancy_o0.npz'
CM = ROOT / 'kts/data/mhealthc.npz'
CM_M = ROOT / 'kts/manifest/mhealthc_o0.npz'
CM_F = ROOT / 'kts/folds_v3/mhealthc_o0.npz'
STEP_S = 1.28                               # MHEALTH rows: 2.56 s windows with 50 % overlap

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'pdf.fonttype': 42,
                     'axes.edgecolor': '#8a949e', 'axes.linewidth': .6, 'xtick.color': '#4a5561',
                     'ytick.color': '#4a5561', 'axes.labelcolor': '#24374b'})
ink = '#24374b'; soft = '#5b6670'
c_ref = '#b9c0c6'; c_fit = '#5f8fb8'; c_val = '#6fa27f'; c_test = '#8a77a8'; c_none = '#eef0f2'; c_purge = '#24374b'
c_grp = ['#4f7fa8', '#7fa3c4', '#adc6dc']

# ---------- new period
z = np.load(OCC, allow_pickle=True); m = np.load(OCC_M); f = np.load(OCC_F)['fold']
minute, hz = z['time'], int(z['horizon'])
D = pd.concat([pd.read_csv(OCC_RAW / n) for n in ('datatest.txt', 'datatraining.txt', 'datatest2.txt')])
t0 = pd.to_datetime(D.date).dt.round('1min').min()
st = lambda i: t0 + pd.Timedelta(minutes=int(minute[i]))
ref, tr, te = m['reference'], m['train'], m['test']
assert ref.max() < tr.min() and tr.max() < te.min()
assert minute[tr.max()] + hz < minute[te.min()]
blocks = [(tr[f == k].min(), tr[f == k].max()) for k in range(3)]

fig = plt.figure(figsize=(7.2, 3.25))
outer = fig.add_gridspec(1, 2, width_ratios=[1.32, 1], wspace=.36, left=.085, right=.99, top=.8, bottom=.19)
ax = fig.add_subplot(outer[0])
H = .5
def seg(row, a, b, color, **kw):
    ax.add_patch(Rectangle((mdates.date2num(a), row - H / 2), mdates.date2num(b) - mdates.date2num(a), H, fc=color, lw=0, **kw))

lane = {'Outer split': 2, 'Inner fold 1': 1, 'Inner fold 2': 0}
seg(2, st(0), st(len(minute) - 1), c_none)
seg(2, st(ref.min()), st(ref.max()), c_ref)
seg(2, st(tr.min()), st(tr.max()), c_fit)
seg(2, st(te.min()), st(te.max()), c_test)
for k, (fit_hi, v) in enumerate([(0, 1), (1, 2)]):
    row = 1 - k
    vlo, vhi = blocks[v]
    seg(row, st(blocks[0][0]), st(blocks[fit_hi][1]), c_fit)
    seg(row, st(vlo), st(vhi), c_val)
    # fit rows whose 15-minute label reaches the validation block are purged
    ax.plot([mdates.date2num(st(vlo))] * 2, [row - H / 2 - .08, row + H / 2 + .08], color=c_purge, lw=1.1)
ax.plot([mdates.date2num(st(te.min()))] * 2, [2 - H / 2 - .08, 2 + H / 2 + .08], color=c_purge, lw=1.1)
ax.set_ylim(-.55, 2.75)
ax.set_yticks(list(lane.values()), list(lane.keys()))
ax.tick_params(axis='y', length=0, labelsize=6.6)
ax.set_xlim(mdates.date2num(st(0)) - .1, mdates.date2num(st(len(minute) - 1)) + .1)
ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
ax.tick_params(axis='x', labelsize=6)
ax.spines[['top', 'right', 'left']].set_visible(False)
ax.set_xlabel('Date in 2015 (one row = one minute)', fontsize=6.6)
mid = lambda a, b: mdates.date2num(st(a)) + (mdates.date2num(st(b)) - mdates.date2num(st(a))) / 2
ax.text(mid(tr.min(), tr.max()), 2, f'TRAIN: {len(tr):,} scored rows', ha='center', va='center', fontsize=6, color='white')
ax.text(mid(te.min(), te.max()), 2, f'TEST\n{len(te):,} rows', ha='center', va='center', fontsize=5.8, color='white')
ax.text(mid(ref.min(), ref.max()), 2.42, 'reference', ha='center', va='bottom', fontsize=5.6, color=soft)
ax.text(mid(te.max(), len(minute) - 1), 2, 'not used\nin this split', ha='center', va='center', fontsize=5.6, color=soft)
for k, v in enumerate((1, 2)):
    ax.text(mid(*blocks[v]), 1 - k, 'validate', ha='center', va='center', fontsize=5.8, color='white')
    ax.text(mid(blocks[0][0], blocks[v - 1][1]), 1 - k, 'fit', ha='center', va='center', fontsize=5.8, color='white')
ax.annotate(f'purge: label horizon ({hz} min)\nends before next block', xy=(mdates.date2num(st(te.min())), 2 + H / 2 + .08),
            xytext=(mdates.date2num(st(te.min())) + .3, 2.62), fontsize=5.6, color=ink, va='bottom',
            arrowprops=dict(arrowstyle='->', color=ink, lw=.5))
x1, x2 = mdates.date2num(pd.Timestamp('2015-02-05')), mdates.date2num(pd.Timestamp('2015-02-08'))
ax.plot([x1, x1, x2, x2], [2.3, 2.38, 2.38, 2.3], color=ink, lw=.6)
ax.text((x1 + x2) / 2, 2.42, 'Fig. 1 excerpt', ha='center', va='bottom', fontsize=5.6, color=ink)
fig.text(.005, .975, '(a) New period: Occupancy detection (one room), TEST = later days', fontsize=7.0, color=ink,
         fontweight='bold', va='top')
fig.text(.005, .925, '$x$: temperature, humidity, light, CO$_2$, humidity ratio;  $y$: room occupied 15 min later',
         fontsize=6, color=soft, va='top')
fig.text(.535, .925, '$x$: 84 motion features per 2.56 s window;  $y$: one of 12 activities',
         fontsize=6, color=soft, va='top')

# ---------- new unit
zc = np.load(CM, allow_pickle=True); mc = np.load(CM_M); fc = np.load(CM_F)['fold']
unit = zc['unit']; yc = zc['y']
ref_u = np.unique(unit[mc['reference']]); te_u = np.unique(mc['unit_test'])
grp = {}
for u_, g in zip(mc['unit_train'], fc):
    grp.setdefault(int(u_), set()).add(int(g))
assert all(len(v) == 1 for v in grp.values())
assert not set(grp) & set(te_u.tolist()) and not set(grp) & set(ref_u.tolist())
tr_u = sorted(grp, key=lambda u_: (min(grp[u_]), u_))
cells = [('ref', u_) for u_ in ref_u] + [(min(grp[u_]), u_) for u_ in tr_u] + [('test', u_) for u_ in te_u]
assert len(cells) == len(np.unique(unit))
gb = outer[1].subgridspec(1, 2, width_ratios=[1.75, 1.25], wspace=.08)
axu = fig.add_subplot(gb[0]); axk = fig.add_subplot(gb[1], sharey=axu)
minutes = {int(u_): (unit == u_).sum() * STEP_S / 60 for u_ in np.unique(unit)}
H2 = .62
role_name = lambda r: 'reference' if r == 'ref' else 'TEST' if r == 'test' else f'TRAIN, group {r + 1}'
for j, (role, u_) in enumerate(cells):
    col = c_ref if role == 'ref' else c_test if role == 'test' else c_fit
    # pale bar = whole recording (windows between activities, history only); solid blocks = labeled activity windows
    axu.add_patch(Rectangle((0, -j - H2 / 2), minutes[int(u_)], H2, fc=col, alpha=.28, lw=0))
    yu = yc[unit == u_]
    edges = np.flatnonzero(np.diff(np.r_[-9, yu, -9]) != 0)
    for lo, hi in zip(edges[:-1], edges[1:]):
        if yu[lo] >= 0:
            axu.add_patch(Rectangle((lo * STEP_S / 60, -j - H2 / 2), (hi - lo) * STEP_S / 60, H2, fc=col, lw=0))
    axu.text(-1, -j, f'person {u_}: {role_name(role)}', ha='right', va='center', fontsize=5.9, color='#4a5561', clip_on=False)
    if role not in ('ref', 'test'):
        for k in range(3):
            axk.add_patch(Rectangle((k + .08, -j - H2 / 2), .84, H2, fc=c_val if role == k else c_fit, lw=0))
            axk.text(k + .5, -j, 'validate' if role == k else 'fit', ha='center', va='center', fontsize=4.6, color='white')
n = len(cells)
axu.set_ylim(-n + .4, 1.3); axu.set_xlim(0, max(minutes.values()) * 1.04)
axu.set_yticks([]); axu.spines[['top', 'right', 'left']].set_visible(False)
axu.tick_params(axis='x', labelsize=6)
axu.set_xlabel('Recording time of each person, minutes (one row = 1.28 s)', fontsize=6.6)
axk.set_xlim(0, 3); axk.axis('off')
axk.text(1.5, 1.05, 'Inner fold', ha='center', va='bottom', fontsize=5.8, color=ink)
for k in range(3):
    axk.text(k + .5, .55, f'{k + 1}', ha='center', va='bottom', fontsize=5.6, color='#4a5561')
axk.text(1.5, -len(ref_u) - len(tr_u) - .2, 'solid: activity\nwindows, labeled\n\npale: between\nactivities,\nhistory only', ha='center', va='top', fontsize=5.4, color=ink)
fig.text(.535, .975, '(b) New unit: MHEALTH (ten persons), TEST = new persons', fontsize=7.0, color=ink, fontweight='bold', va='top')

fig.legend(handles=[Patch(fc=c_ref, label='reference (catch22 normalization only)'),
                    Patch(fc=c_fit, label='TRAIN / fit rows'),
                    Patch(fc=c_val, label='inner validation'),
                    Patch(fc=c_test, label='TEST (labels read once, after refit)'),
                    Patch(fc=c_none, ec='#c9ced3', lw=.4, label='not in this split')],
           loc='lower left', bbox_to_anchor=(.005, 0), ncol=5, frameon=False, fontsize=5.9,
           handlelength=1.1, columnspacing=1.0, borderaxespad=.1)

for ext in ('pdf', 'png'):
    fig.savefig(OUT / f'fig_split.{ext}', dpi=240, facecolor='white')
(OUT / 'fig_split_audit.json').write_text(json.dumps(dict(
    new_period=dict(manifest=str(OCC_M), folds=str(OCC_F), reference=[str(st(ref.min())), str(st(ref.max()))],
                    train=[str(st(tr.min())), str(st(tr.max()))], test=[str(st(te.min())), str(st(te.max()))],
                    n_ref=int(len(ref)), n_train=int(len(tr)), n_test=int(len(te)), horizon_min=hz,
                    blocks=[[str(st(a)), str(st(b))] for a, b in blocks]),
    new_unit=dict(manifest=str(CM_M), folds=str(CM_F), n_units=len(cells), n_ref_units=int(len(ref_u)),
                  n_train_units=len(tr_u), n_test_units=int(len(te_u)), n_train_rows=int(len(mc['train'])),
                  n_test_rows=int(len(mc['test'])), groups={str(g + 1): int(sum(min(v) == g for v in grp.values())) for g in range(3)})), indent=1))
print('ok')
