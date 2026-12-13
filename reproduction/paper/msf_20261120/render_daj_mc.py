"""Monte Carlo simulation figure (ws/analisis_mc.csv): interaction I = (D - C) - (B - A) with 95% bootstrap intervals
over 30 replicates per condition, against TRAIN units, unit heterogeneity sigma_u, and channel noise sigma_e; one factor
varies while the others stay at the centre (20 units, sigma_u 0.75, sigma_e 1.0)."""
from pathlib import Path
import csv
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/trace_e_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / '../outputs/figures'
R = list(csv.DictReader(open(ROOT / 'ws/analisis_mc.csv')))
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'pdf.fonttype': 42, 'axes.edgecolor': '#8a949e',
                     'axes.linewidth': .6, 'xtick.color': '#4a5561', 'ytick.color': '#4a5561', 'axes.labelcolor': '#24374b'})
ink = '#24374b'; col = '#3f7fae'
PAN = [('TRAIN units', '(a)', 'units in TRAIN'), ('unit heterogeneity', '(b)', r'$\sigma_u$ of unit term $u_i$'),
       ('channel noise', '(c)', r'$\sigma_x$ of channel noise')]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.05), sharey=True); fig.subplots_adjust(left=.075, right=.99, top=.95, bottom=.22, wspace=.12)
for ax, (fac, title, xl) in zip(axs, PAN):
    rr = [r for r in R if r['factor'] == fac]; x = list(range(len(rr)))
    y = [float(r['I']) for r in rr]; lo = [float(r['lo']) for r in rr]; hi = [float(r['hi']) for r in rr]
    ax.axhline(0, color='#c9ced3', lw=.7)
    ax.errorbar(x, y, yerr=[[a - b for a, b in zip(y, lo)], [b - a for a, b in zip(y, hi)]], fmt='o-', color=col, ms=3.5, lw=1, elinewidth=.8, capsize=0)
    for xi, r in zip(x, rr):
        ax.text(xi, float(r['hi']) + .12, f"{float(r['members_rnd']):.1f}/{float(r['members_blk']):.1f}", ha='center', va='bottom', fontsize=5.4, color='#5b6670')
    ax.set_xticks(x, [r['level'].rstrip('0').rstrip('.') if '.' in r['level'] else r['level'] for r in rr])
    ax.set_xlabel(xl, fontsize=6.6)
    ax.spines[['top', 'right']].set_visible(False); ax.grid(axis='y', color='#eef0f2', lw=.5)
axs[0].set_ylabel('Interaction $I$ (macro-F1 points)', fontsize=6.6)
axs[0].set_ylim(-.6, 4.3)
for ext in ('pdf', 'png'):
    fig.savefig(OUT / f'fig_mc.{ext}', dpi=240, facecolor='white')

# column-width version: three panels stacked so that the figure matches the height of the table beside it
fig, axs = plt.subplots(3, 1, figsize=(3.45, 3.2), sharey=True); fig.subplots_adjust(left=.16, right=.97, top=.9, bottom=.1, hspace=.75)
for ax, (fac, xl) in zip(axs, [('TRAIN units', 'TRAIN units'), ('unit heterogeneity', r'unit term $\sigma_u$'), ('channel noise', r'channel noise $\sigma_x$')]):
    rr = [r for r in R if r['factor'] == fac]; x = list(range(len(rr)))
    y = [float(r['I']) for r in rr]; lo = [float(r['lo']) for r in rr]; hi = [float(r['hi']) for r in rr]
    ax.axhline(0, color='#c9ced3', lw=.6)
    ax.errorbar(x, y, yerr=[[a - b for a, b in zip(y, lo)], [b - a for a, b in zip(y, hi)]], fmt='o-', color=col, ms=3, lw=.9, elinewidth=.7, capsize=0)
    ax.set_xticks(x, [r['level'].rstrip('0').rstrip('.') if '.' in r['level'] else r['level'] for r in rr], fontsize=6)
    ax.set_xlabel(xl, fontsize=6.3, labelpad=1.5); ax.tick_params(axis='y', labelsize=6); ax.set_xlim(-.4, len(rr) - .6)
    ax.spines[['top', 'right']].set_visible(False); ax.grid(axis='y', color='#eef0f2', lw=.5)
axs[1].set_ylabel('interaction $I$ (macro-F1 points)', fontsize=6.3)
axs[0].set_ylim(-.6, 3.9); axs[0].set_yticks([0, 1, 2, 3])
from matplotlib.lines import Line2D as _L2
fig.legend(handles=[_L2([], [], marker='o', ms=3, color=col, lw=.9), _L2([], [], color=col, lw=.7)],
           labels=['mean interaction over 30 replicates', '95% bootstrap interval'], loc='upper center', ncol=2,
           fontsize=6.2, frameon=False, handlelength=1.6, columnspacing=1.4, bbox_to_anchor=(.56, 1.0), borderaxespad=.2)
for ext in ('pdf', 'png'):
    fig.savefig(OUT / f'fig_mc_col.{ext}', dpi=240, facecolor='white')

# supplement table: every simulated condition
TAB = ROOT / '../outputs/tables/tab_mc.tex'
f2 = lambda v: f"${float(v):+.2f}$".replace('$-', '$-')  # noqa: E731
L = [r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
     r"\textbf{Factor varied} & \textbf{Level} & \textbf{Interaction $I$ [95\% interval]} & \textbf{Gain, random-row} & \textbf{Gain, unit-withholding} & \textbf{Members, random-row} & \textbf{Members, unit-withholding} \\",
     r"\midrule"]
names = {'TRAIN units': 'TRAIN units', 'unit heterogeneity': r'Unit term $\sigma_u$', 'channel noise': r'Channel noise $\sigma_x$'}
for k, (fac, nm) in enumerate(names.items()):
    if k:
        L.append(r"\addlinespace")
    for j, r in enumerate([r for r in R if r['factor'] == fac]):
        L.append(f"{nm if j == 0 else ''} & {r['level']} & {f2(r['I'])} $[{float(r['lo']):+.2f}, {float(r['hi']):+.2f}]$ & {f2(r['gain_rnd'])} & {f2(r['gain_blk'])} & "
                 f"{float(r['members_rnd']):.1f} & {float(r['members_blk']):.1f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
TAB.write_text("\n".join(L) + "\n"); print(TAB.read_text())
