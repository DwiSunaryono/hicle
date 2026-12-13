"""Cost-accuracy trade-off of HiCLE variants on the 142 development tasks (ws/biaya_akurasi.csv): median time per
task on one host against mean macro-F1 difference to the published rule, with 95% bootstrap intervals over 29 datasets.
AutoGluon with TabPFN-3 is drawn for reference; its time covers fitting on supplied short-context features only."""
from pathlib import Path
import csv
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/trace_e_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker

ROOT = Path(__file__).resolve().parent
OUT = ROOT / '../outputs/figures'
R = {r['variant']: r for r in csv.DictReader(open(ROOT / 'ws/biaya_akurasi.csv'))}
SHOW = [('published: 4 scales x 7 learners, K=5', 'published HiCLE', (7, 0)),
        ('scales: short + unit-normalized, K=5', 'short + unit-\nnormalized', (6, -12)),
        ('scales: short only, K=5', 'short context only', (6, -4)),
        ('scales: without long, K=5', 'without long', (-5, 9)),
        ('learners: without HGB (both), K=5', 'without HGB', (-6, -10)),
        ('4 scales x 7 learners, K=1', 'single best\ncandidate', (6, -6)),
        ('scales: joint only, K=5', 'joint only', (6, 0)),
        ('scales: long only, K=5', 'long only', (6, 0)),
        ('AutoGluon + TabPFN-3 (300 s budget)', 'AutoGluon + TabPFN-3', (6, -8))]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'pdf.fonttype': 42, 'axes.edgecolor': '#8a949e',
                     'axes.linewidth': .6, 'xtick.color': '#4a5561', 'ytick.color': '#4a5561', 'axes.labelcolor': '#24374b'})
ink = '#24374b'; hic = '#3f7fae'; ag = '#8a77a8'
fig, ax = plt.subplots(figsize=(3.5, 2.15)); fig.subplots_adjust(left=.16, right=.97, top=.88, bottom=.18)
for v, lab, off in SHOW:
    r = R[v]; x, y, lo, hi = float(r['median_s']), float(r['mean_df1']), float(r['lo']), float(r['hi'])
    col = ag if v.startswith('AutoGluon') else hic
    ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt='o' if not v.startswith('published') else 's', ms=4.5 if v.startswith('published') else 3.6,
                color=col, ecolor=col, elinewidth=.7, capsize=0, alpha=.95, zorder=3)
    ax.annotate(lab, (x, y), xytext=off, textcoords='offset points', fontsize=5.6, color=ink, va='center',
                ha='center' if off[0] == 0 else ('left' if off[0] > 0 else 'right'))
ax.axhline(0, color='#c9ced3', lw=.6, zorder=1)
ax.set_xscale('log'); ax.set_xlim(18, 420)
ax.set_xticks([20, 30, 50, 100, 200, 400], ['20', '30', '50', '100', '200', '400']); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel('Median time per task (s, log scale)', fontsize=6.8)
ax.set_ylabel('Macro-F1 relative to published HiCLE', fontsize=6.8)
ax.spines[['top', 'right']].set_visible(False); ax.grid(axis='y', color='#eef0f2', lw=.5)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], marker='o', ms=3.6, color=hic, lw=.7), Line2D([], [], marker='s', ms=4.5, color=hic, lw=0),
                    Line2D([], [], marker='o', ms=3.6, color=ag, lw=.7)],
           labels=['HiCLE variant', 'published HiCLE', 'AutoGluon + TabPFN-3'], loc='upper center', ncol=3,
           fontsize=5.6, frameon=False, handlelength=1.4, columnspacing=1.0, handletextpad=.4, bbox_to_anchor=(.56, 1.0), borderaxespad=.2)
for ext in ('pdf', 'png'):
    fig.savefig(OUT / f'fig_tradeoff.{ext}', dpi=240, facecolor='white')
