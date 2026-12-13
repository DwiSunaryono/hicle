"""DAJ principal result figures (6 Dec 2026), drawn from verified outputs only:
  fig_interaction.pdf  validation-expansion interaction (splits 0-4 and 5-9) and its selection/aggregation components
  fig_waterfall.pdf    opportunity - regret + aggregation = realized gain, pooled / new units / later periods
  fig_selection.pdf    selection diagnostics under random-row and unit-withholding folds (new units)
  fig_forest.pdf       HiCLE minus each principal comparator, mean over datasets with 95% bootstrap interval
Every plotted value is parsed by daj_angka.py from the analysis outputs (HICLE_REGEN, HICLE_EVAL) and the rendered tables
(DAJ_TABLES); a value that cannot be found stops the render. No value is recomputed or typed here.
Usage: python render_daj_results.py [output folder, default: the DAJ manuscript figures folder]"""
import os
import sys
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/hicle_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import daj_angka as A  # every plotted value is parsed from the analysis outputs

HERE = Path(__file__).resolve().parent
TAB = HERE / '../outputs/tables'
out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / '../outputs/figures'
out.mkdir(parents=True, exist_ok=True)
SOURCES = []


def src(path, line):
    SOURCES.append((path, line))


def check():
    for path, line in SOURCES:
        p = HERE / path if not str(path).startswith('/') else Path(path)
        if line not in p.read_text():
            raise SystemExit(f'not found in {path}: {line}')


plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'mathtext.fontset': 'cm', 'font.size': 7,
                     'axes.edgecolor': '#8a949e', 'axes.linewidth': .6, 'xtick.color': '#4a5561', 'ytick.color': '#4a5561',
                     'axes.labelcolor': '#24374b', 'xtick.major.width': .5, 'ytick.major.width': .5})
ink = '#24374b'; grey = '#8a949e'; grid = '#e3e7eb'
c_rand = '#b5655a'; c_block = '#3f7fae'; c_reg = '#8a77a8'; c_agg = '#5f9e78'; c_g = '#6b8fb3'; c_total = '#3c4b5c'


def zero(ax, axis='y'):
    (ax.axhline if axis == 'y' else ax.axvline)(0, color=grey, lw=.6, zorder=0)


def clean(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


# ---------------- Figure: interaction ----------------
T_ = A.teori()
def _est(v, p):  # a term counts as established when its bootstrap interval excludes zero and its Wilcoxon p is below 0.05
    return (v[1] > 0 or v[2] < 0) and p < 0.05
_n = {b: T_["inter"][(b, "I")][4] for b in ("0-4", "5-9")}
rounds = [f'Splits 0–4\n({_n["0-4"]} datasets)', f'Splits 5–9\n({_n["5-9"]} datasets)']
eff = {k: [T_["fact"][(b, "dT")][k] for b in ("0-4", "5-9")] for k in ("random", "blocked")}
inter = [T_["inter"][(b, "I")][:3] for b in ("0-4", "5-9")]
comp = {"selection": [T_["inter"][(b, "regret")][:3] for b in ("0-4", "5-9")], "aggregation": [T_["inter"][(b, "aggregation")][:3] for b in ("0-4", "5-9")]}
_sh = T_["share"]; _ok = {b: [_est(comp["selection"][i], _sh[b][1]), _est(comp["aggregation"][i], _sh[b][2])] for i, b in enumerate(("0-4", "5-9"))}
def _lab(b):
    est = [n for n, ok in zip(("selection", "aggregation"), _ok[b]) if ok]
    return "no term passes both tests" if not est else (" and ".join(est) + " term established")
xlab_b = [f'Splits 0–4\nselection share {_sh["0-4"][0]:.2f}\n{_lab("0-4")}', f'Splits 5–9 (replication)\nselection share {_sh["5-9"][0]:.2f}\n{_lab("5-9")}']

fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.35), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=.32))
fig.subplots_adjust(left=.07, right=.97, top=.9, bottom=.27)
for r in range(2):
    base = r * 3
    for k, (key, c, lab) in enumerate([('random', c_rand, 'random-row folds'), ('blocked', c_block, 'unit-withholding folds')]):
        m, lo, hi = eff[key][r]
        x = base + k * .8
        a1.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt='o', ms=5, color=c, ecolor=c, elinewidth=1.1, capsize=0, zorder=3)
        a1.text(x, hi + .25, f'{m:+.2f}'.replace('-', '−'), ha='center', va='bottom', fontsize=6.6, color=ink)
    m, lo, hi = inter[r]
    x = base + 1.9
    a1.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt='D', ms=4.6, color=c_total, elinewidth=1.1, zorder=3)
    a1.text(x, hi + .25, f'{m:+.2f}', ha='center', va='bottom', fontsize=6.6, color=ink, fontweight='bold')
zero(a1); clean(a1)
a1.set_xticks([.95, 3.95]); a1.set_xticklabels(rounds); a1.tick_params(axis='x', length=0, pad=2)
a1.set_xlim(-.5, 5.4); a1.set_ylim(min(-4.6, min(v[1] for k in eff for v in eff[k]) - 2.2), max(v[2] for v in inter + eff['blocked']) + 1.2)
a1.set_ylabel('macro-F1 points (95% interval)')
a1.set_title('(a) Gain from adding three scales, by validation', fontsize=7.4, color=ink, loc='left')
a1.yaxis.grid(True, color=grid, lw=.5); a1.set_axisbelow(True)
from matplotlib.lines import Line2D
a1.legend(handles=[Line2D([], [], marker='o', ls='', color=c_rand, ms=4.5, label='random-row folds'),
                   Line2D([], [], marker='o', ls='', color=c_block, ms=4.5, label='unit-withholding folds'),
                   Line2D([], [], marker='D', ls='', color=c_total, ms=4, label='interaction (blocked \u2212 random)')],
          loc='lower left', fontsize=5.8, frameon=False, handletextpad=.2, borderaxespad=.2)
for r in range(2):
    for k, (key, c) in enumerate([('selection', c_reg), ('aggregation', c_agg)]):
        m, lo, hi = comp[key][r]
        x = r * 2.2 + k * .8
        a2.bar(x, m, width=.6, color=c, alpha=.55 if r == 1 else .85, edgecolor=c, lw=.6)
        a2.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt='none', ecolor=ink, elinewidth=.9)
        a2.text(x, hi + .2, f'{m:+.2f}', ha='center', va='bottom', fontsize=6.4, color=ink)
zero(a2); clean(a2)
a2.set_xticks([.4, 2.6]); a2.set_xticklabels(xlab_b, fontsize=5.8)
a2.tick_params(axis='x', length=0)
a2.set_ylim(min(-1.6, min(v[1] for k in comp for v in comp[k]) - .6), max(v[2] for k in comp for v in comp[k]) + 1.6); a2.set_xlim(-.6, 3.8)
a2.set_title('(b) Interaction = selection + aggregation terms', fontsize=7.4, color=ink, loc='left')
a2.yaxis.grid(True, color=grid, lw=.5); a2.set_axisbelow(True)
a2.text(-.3, a2.get_ylim()[1] - .4, 'selection', color=c_reg, fontsize=6.4, fontweight='bold')
a2.text(.62, a2.get_ylim()[1] - .4, 'aggregation', color=c_agg, fontsize=6.4, fontweight='bold')
fig.savefig(out / 'fig_interaction.pdf'); fig.savefig(out / 'fig_interaction_preview.png', dpi=170); plt.close(fig)

# ---------------- Figure: waterfall ----------------
_al = T_["aligned"]
W = {f'{lab} ({_al[k]["n"]} datasets)': {t: _al[k][t] for t in ("G", "dR", "dB", "dT")} for k, lab in (("all", "every dataset"), ("unit", "new units"), ("time", "later periods"))}
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3), sharey=True)
fig.subplots_adjust(left=.07, right=.99, top=.97, bottom=.2, wspace=.12)
labels = ['opportunity', 'regret', 'aggregation', 'realized']
for ax, letter, (name, d) in zip(axs, ('(a)', '(b)', '(c)'), W.items()):
    g, r, b, tt = d['G'][0], d['dR'][0], d['dB'][0], d['dT'][0]
    # each step's interval is drawn at its end point: start +/- the term's own 95% interval (sign of the step)
    steps = [(0, g, c_g, (g, d['G'][1], d['G'][2])), (g, g - r, c_reg, (g - r, g - d['dR'][2], g - d['dR'][1])),
             (g - r, g - r + b, c_agg, (g - r + b, g - r + d['dB'][1], g - r + d['dB'][2])), (0, tt, c_total, d['dT'])]
    for i, (y0, y1, c, (e, lo, hi)) in enumerate(steps):
        ax.bar(i, y1 - y0, bottom=y0, width=.62, color=c, alpha=.8, edgecolor=c, lw=.6)
        ax.errorbar(i, e, yerr=[[e - lo], [hi - e]], fmt='none', ecolor=ink, elinewidth=.8, capsize=0)
        val = {0: g, 1: r, 2: b, 3: tt}[i]  # magnitudes: the step direction is drawn, and the panel formula carries the signs
        ax.text(i, max(hi, y0, y1) + .08, f'{val:.2f}'.replace('-', '\u2212'), fontsize=6.2, color=ink, va='bottom', ha='center')
        if i < 2:
            ax.plot([i + .31, i + .69], [y1, y1], color=grey, lw=.5, ls=':')
    ax.plot([2.31, 2.69], [g - r + b, g - r + b], color=grey, lw=.5, ls=':')
    zero(ax); clean(ax)
    ax.text(.03, .97, name, transform=ax.transAxes, ha='left', va='top', fontsize=6.8, color=ink, fontweight='bold')
    ax.text(.03, .86, 'realized = opportunity − regret + aggregation', transform=ax.transAxes, ha='left', va='top', fontsize=5.6, color='#5b6670')
    ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=6.2); ax.tick_params(axis='x', length=0)
    ax.yaxis.grid(True, color=grid, lw=.5); ax.set_axisbelow(True)
axs[0].set_ylabel('macro-F1 points'); axs[0].set_ylim(-.6, 6.4)
fig.text(.07, .02, 'opportunity: gain of best candidate;  regret: loss from selecting other candidates;  aggregation: benefit of averaging five;  realized: committee gain',
         fontsize=5.8, color='#5b6670', ha='left')
fig.savefig(out / 'fig_waterfall.pdf'); fig.savefig(out / 'fig_waterfall_preview.png', dpi=170); plt.close(fig)

# column-width waterfall: three groups on one axis, term identity by colour and legend
fig, ax = plt.subplots(figsize=(3.45, 2.85))
fig.subplots_adjust(left=.13, right=.99, top=.98, bottom=.25)
cols = (c_g, c_reg, c_agg, c_total)
for gi, (name, d) in enumerate(W.items()):
    g, r, b, tt = d['G'][0], d['dR'][0], d['dB'][0], d['dT'][0]
    steps = [(0, g, (g, d['G'][1], d['G'][2])), (g, g - r, (g - r, g - d['dR'][2], g - d['dR'][1])),
             (g - r, g - r + b, (g - r + b, g - r + d['dB'][1], g - r + d['dB'][2])), (0, tt, d['dT'])]
    for i, (y0, y1, (e, lo, hi)) in enumerate(steps):
        x = gi * 5 + i
        ax.bar(x, y1 - y0, bottom=y0, width=.8, color=cols[i], alpha=.8, edgecolor=cols[i], lw=.6)
        ax.errorbar(x, e, yerr=[[e - lo], [hi - e]], fmt='none', ecolor=ink, elinewidth=.7, capsize=0)
        val = {0: g, 1: r, 2: b, 3: tt}[i]
        ax.text(x, max(hi, y0, y1) + .08, f'{val:.2f}', fontsize=5.2, color=ink, va='bottom', ha='center')
        if i < 3:
            ax.plot([x + .4, x + .6], [y1, y1] if i < 2 else [g - r + b] * 2, color=grey, lw=.5, ls=':')
ax.set_xticks([1.5, 6.5, 11.5]); ax.set_xticklabels([n.replace(' (', '\n(') for n in W], fontsize=6.0); ax.tick_params(axis='x', length=0)
zero(ax); clean(ax); ax.yaxis.grid(True, color=grid, lw=.5); ax.set_axisbelow(True)
ax.set_ylabel('macro-F1 points', fontsize=6.2); ax.tick_params(axis='y', labelsize=6); ax.set_ylim(-.6, 4.9); ax.set_xlim(-.7, 14.7)
from matplotlib.patches import Patch as _P
ax.legend(handles=[_P(fc=c, alpha=.8, label=l) for c, l in zip(cols, ('opportunity: gain of best candidate', 'regret: loss from selecting others',
          'aggregation: benefit of averaging five', 'realized: committee gain'))], ncol=2, fontsize=5.3, frameon=False, loc='upper left',
          bbox_to_anchor=(-.13, -.19), handlelength=1.1, columnspacing=.9, borderaxespad=0)
ax.text(.02, .985, 'realized = opportunity \u2212 regret + aggregation', transform=ax.transAxes, fontsize=5.6, color='#5b6670', va='top')
fig.savefig(out / 'fig_waterfall_col.pdf'); fig.savefig(out / 'fig_waterfall_col_preview.png', dpi=240); plt.close(fig)

# ---------------- Figure: selection diagnostics ----------------
M_ = A.mekanisme(); F_ = T_["fact"]; RV = T_["rev"]
# each panel: plotted values, y-range, title, how to read it, and which direction is better
panels = [
    ([(F_[("0-4", "rho1")]["random"], F_[("0-4", "rho1")]["blocked"]), (F_[("5-9", "rho1")]["random"], F_[("5-9", "rho1")]["blocked"])], (0, 1),
     'rank agreement', 'OOF rank vs TEST rank\n(Spearman)', 'higher is better', '{:.2f}'),
    ([(F_[("0-4", "opt1")]["random"], F_[("0-4", "opt1")]["blocked"]), (F_[("5-9", "opt1")]["random"], F_[("5-9", "opt1")]["blocked"])], (-6, 26),
     'validation optimism', 'OOF minus TEST F1 of five\nselected, points', 'zero is best', '{:.1f}'),
    ([(M_["regret_single_random"], M_["regret_single"]), None], (0, 8),
     'regret, single candidate', 'best minus selected TEST F1,\npoints', 'lower is better', '{:.1f}'),
    ([(M_["regret_comm_random"], M_["regret_comm"]), None], (0, 8),
     'regret, committee of five', 'best minus committee TEST F1,\npoints', 'lower is better', '{:.1f}'),
    ([((RV[("0-4", "random")][2], None, None), (RV[("0-4", "blocked")][2], None, None)), ((RV[("5-9", "random")][2], None, None), (RV[("5-9", "blocked")][2], None, None))], (0, .8),
     'reversal share', 'changed selections scoring\nlower on TEST (7 \u2192 28)', 'lower is better', '{:.2f}'),
]
fig, axs = plt.subplots(1, 5, figsize=(7.2, 1.8))
fig.subplots_adjust(left=.045, right=.995, top=.74, bottom=.27, wspace=.42)
for ax, (vals, lim, ttl, how, better, fmt) in zip(axs, panels):
    for r, pair in enumerate(vals):
        if pair is None:
            continue
        for k, ((m, lo, hi), c) in enumerate(zip(pair, (c_rand, c_block))):
            x = k + (r - .5) * .28 if vals[1] is not None else k
            mk = 'o' if r == 0 else 's'
            if lo is None:
                ax.plot(x, m, mk, ms=4.6, color=c, mfc=c if r == 0 else 'white', mew=1)
            else:
                ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt=mk, ms=4.4, color=c, mfc=c if r == 0 else 'white', mew=1, elinewidth=1)
            if r == 0:  # value of the development round beside its marker
                ax.text(x - .13, m, fmt.format(0 if abs(m) < .05 else m).replace('-', '\u2212'), ha='right', va='center', fontsize=5.6, color=ink)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['random-row', 'unit-\nwithholding'], fontsize=6.0)
    for lab, c in zip(ax.get_xticklabels(), (c_rand, c_block)):
        lab.set_color(c)
    ax.tick_params(axis='x', length=0)
    ax.set_xlim(-.75, 1.6); ax.set_ylim(*lim)
    ax.text(0, 1.25, ttl, transform=ax.transAxes, fontsize=6.5, color=ink, fontweight='bold', va='bottom')
    ax.text(0, 1.03, how, transform=ax.transAxes, fontsize=5.6, color=grey, va='bottom', linespacing=1.1)
    ax.text(1, .99, better, transform=ax.transAxes, fontsize=5.4, color=ink, ha='right', va='top', style='italic')
    zero(ax); clean(ax); ax.yaxis.grid(True, color=grid, lw=.5); ax.set_axisbelow(True)
axs[0].set_yticks([0, .2, .4, .6, .8, 1])
fig.text(.045, .02, 'filled markers: splits 0\u20134 (development round);  open markers: splits 5\u20139 (retest), where available;  whiskers: 95% bootstrap intervals over datasets',
         fontsize=5.8, color=grey)
fig.savefig(out / 'fig_selection.pdf'); fig.savefig(out / 'fig_selection_preview.png', dpi=170); plt.close(fig)

# ---------------- Figure: forest ----------------
rows = A.forest()
fig, ax = plt.subplots(figsize=(7.2, 3.4))
fig.subplots_adjust(left=.25, right=.60, top=.89, bottom=.13)
tr = ax.get_yaxis_transform()  # x in axes fraction, y in data
y = 0; yt = []; ylab = []
for r in rows:
    if r[1] is None:
        ax.text(-.62, y, r[0], fontsize=6.4, color=ink, fontweight='bold', va='center', ha='left', transform=tr, clip_on=False)
        y -= 1
        continue
    m, lo, hi, pos, p = r[1]
    c = c_block if lo > 0 else grey
    ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt='o', ms=3.8, color=c, elinewidth=1.1, capsize=0)
    yt.append(y); ylab.append(r[0])
    ax.text(1.04, y, f'{m:+.2f} [{lo:+.2f}, {hi:+.2f}]'.replace('-', '\u2212'), fontsize=6.2, color=ink, va='center', transform=tr, clip_on=False)
    ax.text(1.62, y, pos, fontsize=6.2, color=ink, va='center', ha='center', transform=tr, clip_on=False)
    ax.text(1.86, y, p, fontsize=6.2, color=ink, va='center', ha='center', transform=tr, clip_on=False)
    y -= 1
ax.set_yticks(yt); ax.set_yticklabels(ylab, fontsize=6.4); ax.tick_params(axis='y', length=0)
ax.set_xlim(-1.5, max(9, max(r[1][2] for r in rows if r[1]) + .6)); ax.set_ylim(y + .4, .8)
ax.set_title(' ', loc='left', fontsize=8.4, pad=16)  # single panel: no title, padding keeps room for column headers
zero(ax, 'x'); clean(ax); ax.spines['left'].set_visible(False)
ax.xaxis.grid(True, color=grid, lw=.5); ax.set_axisbelow(True)
ax.set_xlabel('HiCLE minus comparator, macro-F1 points (mean over datasets, 95% bootstrap interval)', fontsize=6.4)
for x, h in ((1.04, 'mean [95% interval]'), (1.62, 'HiCLE higher'), (1.86, '$p_{\\mathrm{Holm}}$')):
    ax.text(x, .95, h, fontsize=6.0, color=grey, va='bottom', ha='left' if x == 1.04 else 'center', transform=tr, clip_on=False)
fig.savefig(out / 'fig_forest.pdf'); fig.savefig(out / 'fig_forest_preview.png', dpi=170); plt.close(fig)

# column-width forest: one leading row per comparator, groups as shaded bands with rotated names; full rows stay in the supplement tables
_keep = [('AutoML\npipelines', [('AutoGluon + TabPFN-3', 'AutoGluon + TabPFN-3'), ('AutoGluon without TabPFN-3', 'AutoGluon, no TabPFN-3'),
                                            ('AutoGluon, grouped bagging', 'AutoGluon, grouped bagging'), ('Multi-scale TabPFN fusion', 'Multi-scale fusion')]),
         ('Design\ncontrols', [('Selected single pair', 'Single pair'), ('Top five within the selected scale', 'Top five, selected scale'),
                               ('Best five within one scale', 'Best five, one scale'), ('Fixed joint scale with HGB', 'Joint scale, HGB')]),
         ('Temporal\nmodels', [(('Sequential networks, 20 rows + short summaries', 'Best of 30 configurations by OOF F1'), 'Sequential network'),
                               (('Convolution-kernel baseline, MiniRocket (Holm, 3 comparisons)', 'Selected by OOF F1'), 'MiniRocket'),
                               (('Convolution-kernel baselines, seed 20118 (Holm, 10 comparisons)', 'Best of 12 kernel configurations'), 'Best of 12 kernels'),
                               (('Contracted HIVE-COTE 2.0, seed 20118 (33 datasets)', 'Single contracted configuration'), 'HIVE-COTE 2.0')])]
_val, _grp = {}, None
for r in rows:
    if r[1] is None:
        _grp = r[0]
    else:
        _val[(_grp, r[0])] = r[1]
def _find(key):
    if isinstance(key, tuple):
        return _val[key]
    hit = [v for (g, n), v in _val.items() if n == key]
    assert len(hit) == 1, key
    return hit[0]
from matplotlib.transforms import blended_transform_factory as _bt
_tint = ['#D7E7F6', '#DCEEDF', '#EADFF3']
fig, ax = plt.subplots(figsize=(3.45, 2.6))
fig.subplots_adjust(left=.37, right=.96, top=.99, bottom=.135)
y = 0; yt = []; ylab = []
for gi, (grp, items) in enumerate(_keep):
    y_top = y + .5
    for key, lab in items:
        m, lo, hi, pos, p = _find(key)
        c = c_block if lo > 0 else grey
        ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt='o', ms=3.2, color=c, elinewidth=1, capsize=0, zorder=3)
        ax.text(hi + .4, y, f'{m:+.2f}'.replace('-', '\u2212'), fontsize=5.4, color=ink, va='center')
        yt.append(y); ylab.append(lab); y -= 1
    y_bot = y + .5
    # one soft tint per group, as in the dataset table; the tint runs under the row labels too
    ax.axhspan(y_bot, y_top, color=_tint[gi], zorder=0, lw=0)
    ax.add_patch(plt.Rectangle((.01, y_bot), .36, y_top - y_bot, transform=_bt(fig.transFigure, ax.transData), color=_tint[gi], lw=0, clip_on=False, zorder=0))
from matplotlib.patches import Patch as _Pa
ax.legend(handles=[_Pa(fc=t, ec='#b7c0c8', lw=.5, label=g.replace('\n', ' ')) for t, (g, _) in zip(_tint, _keep)], loc='upper right',
          fontsize=5.6, frameon=True, facecolor='white', edgecolor='#d5dade', framealpha=1, fancybox=False, handlelength=1.1, borderaxespad=.4)
ax.set_yticks(yt); ax.set_yticklabels(ylab, fontsize=5.7); ax.tick_params(axis='y', length=0); ax.tick_params(axis='x', labelsize=6)
ax.set_xlim(-1.5, 21); ax.set_ylim(y + .5, .5)
zero(ax, 'x'); clean(ax); ax.spines['left'].set_visible(False); ax.xaxis.grid(True, color=grid, lw=.5); ax.set_axisbelow(True)
ax.set_xlabel('HiCLE minus comparator (macro-F1 points)', fontsize=6.0, labelpad=2)
fig.savefig(out / 'fig_forest_col.pdf'); fig.savefig(out / 'fig_forest_col_preview.png', dpi=240); plt.close(fig)
print('written to', out)
