"""Two scenario figures with the same three panels.

Fig. 1, new period: Occupancy detection (UCI), one room.
Fig. 2, new unit: MHEALTH, ten persons.
(a) input channels and label y; (b) history read by each context scale (Section 3.4) at one decision row i;
(c) reference, TRAIN, inner validation, and TEST of split 0.

Choices fixed in advance:
- Fig. 1 excerpt: first three full days inside the split-0 TRAIN period without a recording gap over 30 min;
  decision row 45 min after the first y = 1 row of the excerpt.
- Fig. 2 person: first TRAIN person of split 0 (lowest identifier); decision row 20 rows after the start of
  that person's jogging block.
Counts in (c) are read from the split-0 manifests and the inner folds actually used (folds_v3).
"""
from pathlib import Path
import os, json, hashlib
os.environ.setdefault('MPLCONFIGDIR', '/tmp/trace_e_mpl')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker
from matplotlib.patches import Patch, Rectangle

ROOT = Path(__file__).resolve().parent
OUT = ROOT / '../outputs/figures'
OCC = Path(str(Path(__file__).resolve().parents[1]) + '/panels/occupancy.npz')
OCC_RAW = Path(str(Path(__file__).resolve().parents[1]) + '/raw/occupancy')
OCC_M = ROOT.parent / 'shared_c3_20261119/assets/occupancy_o0.fca476b4053d0374.npz'
OCC_F = ROOT / 'folds_v3/occupancy_o0.npz'
MH = ROOT / 'kts/data/mhealthc.npz'
MH_M = ROOT / 'kts/manifest/mhealthc_o0.npz'
MH_F = ROOT / 'kts/folds_v3/mhealthc_o0.npz'
STEP_S = 1.28                               # MHEALTH rows: 2.56 s windows with 50 % overlap
SHORT, STATE, LONG = 5, 80, 160
LEFT, RIGHT = -200, 30

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'pdf.fonttype': 42,
                     'axes.edgecolor': '#8a949e', 'axes.linewidth': .6, 'xtick.color': '#4a5561',
                     'ytick.color': '#4a5561', 'axes.labelcolor': '#24374b'})
ink = '#24374b'; soft = '#5b6670'; line = '#3f5f7a'; after_line = '#b3bcc4'
c_y0 = '#cfd8e0'; c_y1 = '#c4735f'; c_after = '#eef0f2'
c_short = '#d39a55'; c_long = '#5f8fb8'; c_unit = '#6fa27f'
c_ref = '#b9c0c6'; c_fit = '#5f8fb8'; c_val = '#6fa27f'; c_test = '#8a77a8'; c_none = '#eef0f2'; c_purge = '#24374b'


def title(fig, x, y, text):
    fig.text(x, y, text, fontsize=7.2, color=ink, fontweight='bold', va='top')


def label_strip(ax, x, lab, mode, width):
    """Binary labels as two colours; activity labels as one colour with the activity number, -1 pale."""
    if mode == 'binary':
        ax.fill_between(x, 0, 1, where=lab == 0, color=c_y0, lw=0, step='mid')
        ax.fill_between(x, 0, 1, where=lab == 1, color=c_y1, lw=0, step='mid')
    else:
        ax.fill_between(x, 0, 1, where=lab < 0, color=c_y0, lw=0, step='mid')
        ax.fill_between(x, 0, 1, where=lab >= 0, color=c_y1, lw=0, step='mid')
        edges = np.flatnonzero(np.diff(np.r_[-9, lab, -9]) != 0)
        for lo, hi in zip(edges[:-1], edges[1:]):
            if lab[lo] >= 0 and x[hi - 1] - x[lo] >= width:
                ax.text((x[lo] + x[hi - 1]) / 2, .5, str(lab[lo] + 1), ha='center', va='center', fontsize=5, color='white')
    ax.set_ylim(0, 1); ax.set_yticks([])
    ax.set_ylabel('Label $y$', fontsize=6.4, rotation=0, ha='right', va='center', labelpad=3)
    ax.spines[['top', 'right', 'left']].set_visible(False)


def panel_a(fig, cell, x, X, names, lab, mode, strip_width):
    g = cell.subgridspec(len(names) + 1, 1, height_ratios=[1] * len(names) + [.5], hspace=.16)
    axs = [fig.add_subplot(g[k]) for k in range(len(names) + 1)]
    for a in axs[1:]:
        a.sharex(axs[0])
    shade = lab == 1 if mode == 'binary' else lab >= 0
    for a, v, name in zip(axs, X.T, names):
        a.plot(x, v, color=line, lw=.55)
        a.fill_between(x, 0, 1, where=shade, transform=a.get_xaxis_transform(), color=c_y1, alpha=.14, lw=0, step='mid')
        a.set_ylabel(name, fontsize=6.1, rotation=0, ha='right', va='center', labelpad=3)
        a.tick_params(axis='y', labelsize=5.6, length=2); a.tick_params(axis='x', labelbottom=False, length=0)
        a.spines[['top', 'right']].set_visible(False)
        a.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
    label_strip(axs[-1], x, lab, mode, strip_width)
    axs[-1].tick_params(axis='x', labelbottom=True, labelsize=6, length=2.5)
    return axs


def panel_b(fig, cell, rel, X, names, lab, mode, xlabel):
    g = cell.subgridspec(len(names) + 2, 1, height_ratios=[2.6] + [1] * len(names) + [.5], hspace=.16)
    axg = fig.add_subplot(g[0])
    axs = [fig.add_subplot(g[k], sharex=axg) for k in range(1, len(names) + 2)]
    for a in [axg] + axs:
        a.set_xlim(LEFT - .5, RIGHT + .5)
        a.spines[['top', 'right']].set_visible(False)
        a.axvspan(.5, RIGHT + .5, color=c_after, lw=0, zorder=0)
        a.axvline(0, color=ink, lw=.8, ls=(0, (3, 2)), zorder=5)

    def bar(row, lo, hi, color, alpha=1., h=.56):
        axg.add_patch(Rectangle((lo - .5, row - h / 2), hi - lo + 1, h, fc=color, alpha=alpha, lw=0, zorder=2))
    rows = ['Short-context', 'Long-context', 'Joint', 'Unit-\nnormalized']
    for r in range(4):
        yy = 3 - r
        if r in (1, 2):
            bar(yy, -LONG, 0, c_long, .85)
        if r == 3:
            bar(yy, LEFT - 1, 0, c_unit, .85)
        if r in (0, 2, 3):
            bar(yy, -STATE, -SHORT - 1, c_short, .6, h=.22)
            bar(yy, -SHORT, 0, c_short, 1.)
    axg.set_ylim(-.6, 3.6); axg.set_yticks(range(4), rows[::-1])
    axg.tick_params(axis='y', length=0, labelsize=6.1); axg.tick_params(axis='x', labelbottom=False, length=0)
    axg.spines[['left', 'bottom']].set_visible(False)
    axg.text(-LONG + 3, 2, '160 rows', va='center', fontsize=5.8, color='white')
    axg.text(LEFT + 2, 0, '← from unit start', va='center', fontsize=5.8, color='white')
    axg.text(-STATE - 3, 3, 'state windows 5, 20, 80', va='center', ha='right', fontsize=5.8, color=soft)
    axg.text(RIGHT / 2, 1.5, 'after\nrow $i$:\nnot\nused', ha='center', va='center', fontsize=5.6, color=soft)
    for a, v, name in zip(axs[:-1], X.T, names):
        a.axvspan(LEFT - .5, .5, color=c_unit, alpha=.07, lw=0, zorder=0)
        a.axvspan(-LONG - .5, .5, color=c_long, alpha=.10, lw=0, zorder=0)
        a.axvspan(-STATE - .5, -SHORT - .5, color=c_short, alpha=.12, lw=0, zorder=0)
        a.axvspan(-SHORT - .5, .5, color=c_short, alpha=.38, lw=0, zorder=0)
        a.plot(rel[rel <= 0], v[rel <= 0], color=line, lw=.7, zorder=3)
        a.plot(rel[rel >= 0], v[rel >= 0], color=after_line, lw=.7, zorder=3)
        a.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(2))
        a.set_ylabel(name, fontsize=6.1, rotation=0, ha='right', va='center', labelpad=3)
        a.tick_params(axis='y', labelsize=5.6, length=2); a.tick_params(axis='x', labelbottom=False, length=0)
    label_strip(axs[-1], rel.astype(float), lab, mode, 12)
    axs[-1].tick_params(axis='x', labelbottom=True, labelsize=6, length=2.5)
    axs[-1].set_xlabel(xlabel, fontsize=6.5)
    return axg, axs


def legend(fig, label_handles, role_handles):
    scale = [Patch(fc=c_short, label='short history: 5 rows; state windows up to 80'),
             Patch(fc=c_long, alpha=.85, label='160 previous rows'),
             Patch(fc=c_unit, alpha=.85, label='all rows of the unit up to row $i$'),
             Patch(fc=c_after, ec='#c9ced3', lw=.4, label='rows after $i$, outside every scale')]
    fig.legend(handles=label_handles + scale + role_handles, loc='lower left', bbox_to_anchor=(.005, 0), ncol=4,
               frameon=False, fontsize=5.9, handlelength=1.1, columnspacing=1.1, borderaxespad=.1)


roles = [Patch(fc=c_ref, label='reference (catch22 normalization only)'), Patch(fc=c_fit, label='TRAIN / fit rows'),
         Patch(fc=c_val, label='inner validation'), Patch(fc=c_test, label='TEST (labels read once, after final fit on TRAIN)')]
GRID = dict(left=.125, right=.985, top=.965, bottom=.19)
# split figure: outer split and inner folds of both examples, one row per deployment protocol
fs = plt.figure(figsize=(7.2, 4.1))
GS = fs.add_gridspec(2, 1, height_ratios=[1.35, 1.75], hspace=.45, left=.125, right=.985, top=.965, bottom=.16)

# =================== Fig. 1: new period, one room
z = np.load(OCC, allow_pickle=True); m = np.load(OCC_M); f = np.load(OCC_F)['fold']
X, y, minute, hz = z['X'].astype(float), z['y'], z['time'], int(z['horizon'])
X[:, 4] *= 1000                            # humidity ratio in g/kg
D = pd.concat([pd.read_csv(OCC_RAW / n) for n in ('datatest.txt', 'datatraining.txt', 'datatest2.txt')])
t0 = pd.to_datetime(D.date).dt.round('1min').min()
stamp = t0 + pd.to_timedelta(minute, unit='min')
ref, tr, te = m['reference'], m['train'], m['test']
assert ref.max() < tr.min() and tr.max() < te.min() and minute[tr.max()] + hz < minute[te.min()]
start = stamp[tr.min()].normalize() + pd.Timedelta(days=1)
while True:
    end = start + pd.Timedelta(days=3)
    ix = np.flatnonzero((stamp >= start) & (stamp < end))
    if np.diff(minute[ix]).max() <= 30 and stamp[ix[0]] - start <= pd.Timedelta(minutes=30):
        break
    start += pd.Timedelta(days=1)
assert ix.max() <= tr.max() and not np.isin(ix, te).any()
first1 = ix[np.flatnonzero(y[ix] == 1)[0]]
dec = int(np.flatnonzero(minute == minute[first1] + 45)[0]); assert y[dec] == 1
win = np.flatnonzero((minute >= minute[dec] + LEFT) & (minute <= minute[dec] + RIGHT))
rel = minute[win] - minute[dec]
names = ['Temperature\n(°C)', 'Relative\nhumidity (%)', 'Light\n(lux)', 'CO$_2$\n(ppm)', 'Humidity\nratio (g/kg)']

fig = plt.figure(figsize=(7.2, 4.1))
top = fig.add_gridspec(1, 2, width_ratios=[1.12, 1], wspace=.34, **GRID)
axa = panel_a(fig, top[0], stamp[ix], X[ix], names, y[ix], 'binary', 0)
axa[-1].xaxis.set_major_locator(mdates.DayLocator()); axa[-1].xaxis.set_major_formatter(mdates.DateFormatter('%a %d %b'))
axa[-1].set_xlim(start, end); axa[-1].set_xlabel('Time (one row = one minute)', fontsize=6.5)
axa[2].annotate('Sat: light rises, $y=0$', xy=(pd.Timestamp('2015-02-07 11:00'), 380),
                xytext=(pd.Timestamp('2015-02-06 12:00'), 1150), fontsize=5.8, color=ink,
                arrowprops=dict(arrowstyle='->', color=ink, lw=.5))
axa[0].axvline(stamp[dec], color=ink, lw=.7, ls=(0, (3, 2)))
axa[0].text(stamp[dec], 1.06, 'row $i$ at right', transform=axa[0].get_xaxis_transform(), ha='center', va='bottom', fontsize=5.8, color=ink)
axg, axb = panel_b(fig, top[1], rel, X[win], names, y[win], 'binary',
                   f'Minutes relative to row $i$ ({stamp[dec]:%a %H:%M}, $y_i=1$)')
step = rel[np.argmax(np.diff(X[win, 2]) > 150) + 1]
axb[2].annotate('lights on', xy=(step, X[dec, 2] * .55), xytext=(step - 75, X[dec, 2] * .55), fontsize=5.8,
                color=ink, va='center', arrowprops=dict(arrowstyle='->', color=ink, lw=.5))

ax = fs.add_subplot(GS[0])
H = .5
def seg(row, a, b, color):
    ax.add_patch(Rectangle((mdates.date2num(a), row - H / 2), mdates.date2num(b) - mdates.date2num(a), H, fc=color, lw=0))
blocks = [(tr[f == k].min(), tr[f == k].max()) for k in range(3)]
st = lambda i: stamp[i]
seg(2, st(0), st(len(minute) - 1), c_none); seg(2, st(ref.min()), st(ref.max()), c_ref)
seg(2, st(tr.min()), st(tr.max()), c_fit); seg(2, st(te.min()), st(te.max()), c_test)
mid = lambda a, b: mdates.date2num(st(a)) + (mdates.date2num(st(b)) - mdates.date2num(st(a))) / 2
for k, (fit_hi, v) in enumerate([(0, 1), (1, 2)]):
    seg(1 - k, st(blocks[0][0]), st(blocks[fit_hi][1]), c_fit); seg(1 - k, st(blocks[v][0]), st(blocks[v][1]), c_val)
    # fit rows whose 15-minute label reaches the validation block are purged
    ax.plot([mdates.date2num(st(blocks[v][0]))] * 2, [1 - k - H / 2 - .08, 1 - k + H / 2 + .08], color=c_purge, lw=1.1)
    ax.text(mid(*blocks[v]), 1 - k, 'validate', ha='center', va='center', fontsize=5.8, color='white')
    ax.text(mid(blocks[0][0], blocks[fit_hi][1]), 1 - k, 'fit', ha='center', va='center', fontsize=5.8, color='white')
ax.plot([mdates.date2num(st(te.min()))] * 2, [2 - H / 2 - .08, 2 + H / 2 + .08], color=c_purge, lw=1.1)
ax.set_ylim(-.45, 2.9); ax.set_yticks([2, 1, 0], ['Outer split', 'Inner fold 1', 'Inner fold 2'])
ax.tick_params(axis='y', length=0, labelsize=6.4)
ax.set_xlim(mdates.date2num(st(0)) - .1, mdates.date2num(st(len(minute) - 1)) + .1)
ax.xaxis.set_major_locator(mdates.DayLocator(interval=2)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
ax.tick_params(axis='x', labelsize=6); ax.spines[['top', 'right', 'left']].set_visible(False)
ax.set_xlabel('Date in 2015 (one row = one minute)', fontsize=6.5)
ax.text(mid(tr.min(), tr.max()), 2, f'TRAIN: {len(tr):,} scored rows', ha='center', va='center', fontsize=6, color='white')
ax.text(mid(te.min(), te.max()), 2, f'TEST: {len(te):,} rows', ha='center', va='center', fontsize=6, color='white')
ax.text(mid(ref.min(), ref.max()), 2.4, 'reference', ha='center', va='bottom', fontsize=5.6, color=soft)
ax.text(mid(te.max(), len(minute) - 1), 2, 'not used in this split', ha='center', va='center', fontsize=5.6, color=soft)
ax.annotate(f'purge: label horizon ({hz} min) ends before next block', xy=(mdates.date2num(st(te.min())), 2 + H / 2 + .08),
            xytext=(mdates.date2num(st(te.min())) + .3, 2.55), fontsize=5.6, color=ink, va='bottom',
            arrowprops=dict(arrowstyle='->', color=ink, lw=.5))
x1, x2 = mdates.date2num(start), mdates.date2num(end)
ax.plot([x1, x1, x2, x2], [2.3, 2.38, 2.38, 2.3], color=ink, lw=.6)
ax.text((x1 + x2) / 2, 2.42, 'days in Fig. 1', ha='center', va='bottom', fontsize=5.6, color=ink)

title(fs, .005, ax.get_position().y1 + .035, '(a) New period: one room in Occupancy detection over time (split 0)')
legend(fig, [Patch(fc=c_y0, label='$y=0$: room empty 15 min later'), Patch(fc=c_y1, label='$y=1$: room occupied 15 min later')], [])
for ext in ('pdf', 'png'):
    fig.savefig(OUT / f'fig_input_example.{ext}', dpi=240, facecolor='white')
plt.close(fig)
audit1 = dict(panel=str(OCC), panel_sha256=hashlib.sha256(OCC.read_bytes()).hexdigest(), manifest=str(OCC_M), folds=str(OCC_F),
              excerpt=[str(start), str(end)], decision_time=str(stamp[dec]), light_step_minutes_before=int(-step),
              reference=[str(st(ref.min())), str(st(ref.max()))], train=[str(st(tr.min())), str(st(tr.max()))],
              test=[str(st(te.min())), str(st(te.max()))], n_ref=int(len(ref)), n_train=int(len(tr)), n_test=int(len(te)),
              blocks=[[str(st(a)), str(st(b))] for a, b in blocks])

# =================== Fig. 2: new unit, ten persons
z = np.load(MH, allow_pickle=True); m = np.load(MH_M); f = np.load(MH_F)['fold']
X, y, unit = z['X'].astype(float), z['y'], z['unit']
ref_u = np.unique(unit[m['reference']]); te_u = np.unique(m['unit_test'])
grp = {}
for u_, g in zip(m['unit_train'], f):
    grp.setdefault(int(u_), set()).add(int(g))
assert all(len(v) == 1 for v in grp.values())
assert not set(grp) & set(te_u.tolist()) and not set(grp) & set(ref_u.tolist())
tr_u = sorted(grp, key=lambda u_: (min(grp[u_]), u_))
person = min(grp)
ix = np.flatnonzero(unit == person); ix = ix[np.argsort(z['order'][ix], kind='stable')]
lab = y[ix]
jog = np.flatnonzero(lab == 9)[0]            # stored 9 = activity 10, jogging
dpos = jog + 20; assert lab[dpos] == 9
dec = ix[dpos]
pos_rel = np.arange(len(ix)) - dpos
w = (pos_rel >= LEFT) & (pos_rel <= RIGHT)
# column order of X: mean, SD, min, max of 21 channels (chest acc 0-2, ankle acc 3-5, ankle gyro 6-8,
# ankle magnetometer 9-11, arm acc 12-14, arm gyro 15-17, arm magnetometer 18-20)
cols = [0, 3, 21 + 3, 12, 21 + 12]
names = ['Chest acc. x,\nmean (m/s²)', 'Ankle acc. x,\nmean (m/s²)', 'Ankle acc. x,\nSD (m/s²)',
         'Arm acc. x,\nmean (m/s²)', 'Arm acc. x,\nSD (m/s²)']
mins = np.arange(len(ix)) * STEP_S / 60

fig = plt.figure(figsize=(7.2, 4.1))
top = fig.add_gridspec(1, 2, width_ratios=[1.12, 1], wspace=.34, **GRID)
axa = panel_a(fig, top[0], mins, X[ix][:, cols], names, lab, 'activity', .9)
axa[-1].set_xlim(0, mins[-1]); axa[-1].set_xlabel(f'Minutes of recording, person {person} (one row = 1.28 s)', fontsize=6.5)
axa[0].axvline(mins[dpos], color=ink, lw=.7, ls=(0, (3, 2)))
axa[0].text(mins[dpos], 1.06, 'row $i$ at right', transform=axa[0].get_xaxis_transform(), ha='center', va='bottom', fontsize=5.8, color=ink)
axg, axb = panel_b(fig, top[1], pos_rel[w], X[ix][w][:, cols], names, lab[w], 'activity',
                   f'Rows relative to row $i$ (one row = 1.28 s; $y_i$ = 10, jogging)')

cells = [('ref', u_) for u_ in ref_u] + [(min(grp[u_]), u_) for u_ in tr_u] + [('test', u_) for u_ in te_u]
gc = GS[1].subgridspec(1, 3, width_ratios=[.55, 3.2, .9], wspace=.04)
ax = fs.add_subplot(gc[1]); axk = fs.add_subplot(gc[2], sharey=ax)
role_name = lambda r: 'reference' if r == 'ref' else 'TEST' if r == 'test' else f'TRAIN, group {r + 1}'
H2 = .62
for j, (role, u_) in enumerate(cells):
    col = c_ref if role == 'ref' else c_test if role == 'test' else c_fit
    yu = y[unit == u_]; n_u = len(yu)
    ax.add_patch(Rectangle((0, -j - H2 / 2), n_u * STEP_S / 60, H2, fc=col, alpha=.28, lw=0))
    # solid blocks = labeled activity windows; pale = between activities, history only
    edges = np.flatnonzero(np.diff(np.r_[-9, yu, -9]) != 0)
    for lo, hi in zip(edges[:-1], edges[1:]):
        if yu[lo] >= 0:
            ax.add_patch(Rectangle((lo * STEP_S / 60, -j - H2 / 2), (hi - lo) * STEP_S / 60, H2, fc=col, lw=0))
    tag = '  ← Fig. A.1' if u_ == person else ''
    ax.text(-.6, -j, f'person {u_}: {role_name(role)}', ha='right', va='center', fontsize=5.9, color='#4a5561', clip_on=False)
    if tag:
        ax.text(n_u * STEP_S / 60, -j, tag, ha='left', va='center', fontsize=5.6, color=ink)
    if role not in ('ref', 'test'):
        for k in range(3):
            axk.add_patch(Rectangle((k + .08, -j - H2 / 2), .84, H2, fc=c_val if role == k else c_fit, lw=0))
            axk.text(k + .5, -j, 'validate' if role == k else 'fit', ha='center', va='center', fontsize=4.8, color='white')
n = len(cells)
ax.set_ylim(-n + .4, 1.25)
ax.set_xlim(0, max((unit == u_).sum() for u_ in np.unique(unit)) * STEP_S / 60 * 1.12)
ax.set_yticks([]); ax.spines[['top', 'right', 'left']].set_visible(False); ax.tick_params(axis='x', labelsize=6)
ax.set_xlabel('Minutes of recording of each person (solid: activity windows; pale: between activities)', fontsize=6.5)
axk.set_xlim(0, 3); axk.axis('off')
axk.text(1.5, 1.0, 'Inner fold', ha='center', va='bottom', fontsize=5.8, color=ink)
for k in range(3):
    axk.text(k + .5, .45, f'{k + 1}', ha='center', va='bottom', fontsize=5.6, color='#4a5561')

title(fs, .005, ax.get_position().y1 + .04, '(b) New unit: ten persons in MHEALTH (split 0)')
legend(fig, [Patch(fc=c_y0, label='between activities (no label)'), Patch(fc=c_y1, label='activity window, number = activity')], [])
fs.legend(handles=roles + [Patch(fc=c_none, ec='#c9ced3', lw=.4, label='not in this split')], loc='lower left', bbox_to_anchor=(.005, 0),
          ncol=3, frameon=False, fontsize=5.9, handlelength=1.1, columnspacing=1.1, borderaxespad=.1)
for ext in ('pdf', 'png'):
    fs.savefig(OUT / f'fig_split_example.{ext}', dpi=240, facecolor='white')
for ext in ('pdf', 'png'):
    fig.savefig(OUT / f'fig_unit_example.{ext}', dpi=240, facecolor='white')
audit2 = dict(panel=str(MH), panel_sha256=hashlib.sha256(MH.read_bytes()).hexdigest(), manifest=str(MH_M), folds=str(MH_F),
              person=int(person), decision_position=int(dpos), reference=ref_u.tolist(), train=tr_u,
              test=te_u.tolist(), groups={str(u_): int(min(v) + 1) for u_, v in grp.items()},
              n_train_rows=int(len(m['train'])), n_test_rows=int(len(m['test'])))
(OUT / 'fig_scenarios_audit.json').write_text(json.dumps(dict(new_period=audit1, new_unit=audit2), indent=1))
print(audit1['decision_time'], person, dpos, ref_u, tr_u, te_u)
