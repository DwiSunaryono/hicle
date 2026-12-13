"""Three summary figures of the DAJ manuscript, every value read from the final macro-F1 artefacts (no number typed):
  fig_factorial.pdf   the controlled investigation: 2 x 2 factorial (validation x candidate pool) on new units, with the
                      expansion gain per validation row, the shared opportunity G, the interaction and its replication
                      (<regen>/teori.txt)
  fig_decomp_ag.pdf   HiCLE minus AutoGluon with TabPFN-3 split into a same-feature and an added-history part, per
                      scenario, with descriptive shares (<tables>/tab_decomposition.tex)
  fig_landscape.pdf   performance landscape: HiCLE minus each comparator family; ranges over algorithms are drawn as
                      bands, 95% bootstrap intervals as whiskers (<tables>/tab_main.tex, <eval>/*contrasts.csv)
Inputs as daj_angka.py: HICLE_REGEN, HICLE_EVAL, DAJ_TABLES.
Usage: python render_daj_visual.py <output folder>"""
import csv
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

import daj_angka as A  # noqa: E402

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'mathtext.fontset': 'cm', 'font.size': 7,
                     'axes.edgecolor': '#8a949e', 'axes.linewidth': .6, 'xtick.color': '#4a5561', 'ytick.color': '#4a5561',
                     'axes.labelcolor': '#24374b', 'xtick.major.width': .5, 'ytick.major.width': .5})
ink = '#24374b'; grey = '#8a949e'; soft = '#5b6670'; grid = '#e3e7eb'
c_rand = '#b5655a'; c_block = '#3f7fae'; c_agg = '#5f9e78'; c_g = '#6b8fb3'; c_inc = '#a9b1b8'
fm = lambda x: f'{x:+.2f}'.replace('-', '−')  # noqa: E731
ci = lambda lo, hi: f'[{lo:+.2f}, {hi:+.2f}]'.replace('-', '−')  # noqa: E731
r1 = lambda x: f'{Decimal(str(x)).quantize(Decimal("0.1"), ROUND_HALF_UP):+}'  # noqa: E731  (half up, as in the text: 7.55 -> 7.6)


def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight'); fig.savefig(OUT / f'{name}_preview.png', dpi=200, bbox_inches='tight'); plt.close(fig)


# ---- Visual A: controlled investigation -------------------------------------------------------------------------
T = A.teori()
dT = T['fact'][('0-4', 'dT')]; G = T['fact'][('0-4', 'G')]['random']; I0 = T['inter'][('0-4', 'I')]; I1 = T['inter'][('5-9', 'I')]
assert T['fact'][('0-4', 'G')]['random'] == T['fact'][('0-4', 'G')]['blocked'], 'opportunity differs between regimes'
mem = {}
for ln in A.table_rows('tab_interaction'):
    c = [x.strip() for x in ln.rstrip('\\ ').split('&')]
    m = re.match(r'Long-context members among five, (unit-withholding|random-row)', c[0])
    if m:
        mem['blocked' if m.group(1) == 'unit-withholding' else 'random'] = float(c[1])
assert set(mem) == {'blocked', 'random'}, 'long-context membership rows missing in tab_interaction'
fig, ax = plt.subplots(figsize=(7.2, 3.3)); ax.set_xlim(0, 12); ax.set_ylim(0, 5.25); ax.axis('off')
fig.subplots_adjust(left=0.005, right=0.995, bottom=0.01, top=0.99)
rnd, blk = r'\mathrm{random}', r'\mathrm{unit}'
for x0, x1, h in ((0.05, 4.05, 'Inputs'), (4.3, 8.05, 'Factorial on new units'), (8.3, 11.95, 'Results, macro-F1 points')):
    ax.add_patch(FancyBboxPatch((x0, 0.62), x1 - x0, 4.5, boxstyle='round,pad=0.02,rounding_size=0.08', fc='#f7f9fa', ec=grid, lw=.8))
    ax.text((x0 + x1) / 2, 4.92, h, ha='center', va='center', fontsize=7.6, color=ink, fontweight='bold')
for x in (4.17, 8.17):
    ax.add_patch(FancyArrowPatch((x - .1, 2.9), (x + .12, 2.9), arrowstyle='-|>', mutation_scale=8, color=grey, lw=.8))
# inputs: every symbol used later
L = [(r'candidate $c=(a,l)\in\mathcal{C}=\mathcal{S}\times\mathcal{L}$', ink),
     (r'$\mathcal{S}$: 4 history scales, short, long, joint,', ink), ('      unit-normalized', ink),
     (r'$\mathcal{L}$: 7 learner configurations, HGB and', ink), ('      LightGBM (each plain and class-weighted),', ink),
     ('      ExtraTrees, random forest, logistic regression', ink),
     (r'$P_0=\{\mathrm{short}\}\times\mathcal{L}$: short context only, 7', ink), (r'$P_1=\mathcal{S}\times\mathcal{L}$: four scales, 28 candidates', ink),
     (rf'$\pi={rnd}$: random-row folds, rows of one unit', c_rand), ('      in both fit and validation folds', c_rand),
     (rf'$\pi={blk}$: unit-withholding folds, whole units', c_block), ('      withheld, as in deployment', c_block),
     (r'$K_\pi(P)$: five candidates of $P$ with highest $V_\pi$', ink), (r'$T$: TEST macro-F1 on new units', ink)]
for i, (txt, col) in enumerate(L):
    ax.text(0.18, 4.6 - i * .285, txt, fontsize=6.1, color=col, va='center')
# factorial grid
cx = {0: 5.85, 1: 7.4}
ax.text(cx[0], 4.5, r'$P_0$ (7)', ha='center', va='center', fontsize=7.4, color=ink)
ax.text(cx[1], 4.5, r'$P_1$ (28)', ha='center', va='center', fontsize=7.4, color=ink)
for y, key, sub, (l0, l1), col in ((3.7, 'random', rnd, ('A', 'B'), c_rand), (2.35, 'blocked', blk, ('C', 'D'), c_block)):
    ax.text(4.5, y, rf'$\pi={sub}$', ha='left', va='center', fontsize=7.2, color=col)
    for k, lab in ((0, l0), (1, l1)):
        ax.add_patch(FancyBboxPatch((cx[k] - .5, y - .3), 1.0, .6, boxstyle='round,pad=0.02,rounding_size=0.06', fc='white', ec=col, lw=1))
        ax.text(cx[k], y + .1, lab, ha='center', va='center', fontsize=8, color=col, fontweight='bold')
        ax.text(cx[k], y - .14, rf'$T(K_{{{sub}}}(P_{k}))$', ha='center', va='center', fontsize=5.8, color=soft)
    ax.add_patch(FancyArrowPatch((cx[0] + .53, y), (cx[1] - .53, y), arrowstyle='-|>', mutation_scale=8, color=col, lw=.9))
    ax.text((cx[0] + cx[1]) / 2, y + .5, rf'$\Delta T_{{{sub}}}={l1}-{l0}$', ha='center', va='center', fontsize=6.6, color=col)
ax.text(6.2, 1.45, r'$G=O(P_1)-O(P_0)$, $O(P)=\max_{c\in P}T(c)$', ha='center', va='center', fontsize=6.4, color=ink)
ax.text(6.2, 1.13, 'equal in both rows: same candidates and', ha='center', va='center', fontsize=6.2, color=soft)
ax.text(6.2, 0.88, 'TEST predictions in A, B, C, and D', ha='center', va='center', fontsize=6.2, color=soft)
# results
mr, mb = dT['random'], dT['blocked']
R = [(rf'$\Delta T_{{{rnd}}}$ = {fm(mr[0])}', c_rand, 7.6, 'bold'), (f'{ci(mr[1], mr[2])}, no clear gain from added scales', soft, 6.2, 'normal'),
     (rf'$\Delta T_{{{blk}}}$ = {fm(mb[0])}', c_block, 7.6, 'bold'), (f'{ci(mb[1], mb[2])}, gain from added scales', soft, 6.2, 'normal'),
     (rf'$G$ = {fm(G[0])}', ink, 7.6, 'bold'), (f'{ci(G[1], G[2])}, same opportunity in both rows', soft, 6.2, 'normal'),
     (rf'$\Gamma=\Delta T_{{{blk}}}-\Delta T_{{{rnd}}}$ = {fm(I0[0])}', ink, 7.6, 'bold'), (f'{ci(I0[1], I0[2])}', soft, 6.2, 'normal'), (rf'retest round: $\Gamma$ = {fm(I1[0])} {ci(I1[1], I1[2])}', soft, 6.2, 'normal'),
     (rf'why: long-context members in $K_\pi(P_1)$', ink, 6.6, 'normal'), (f'{mem["random"]:.2f} under random, {mem["blocked"]:.2f} under unit', soft, 6.2, 'normal')]
for (txt, col, fs, fw), y in zip(R, (4.5, 4.22, 3.78, 3.5, 3.06, 2.78, 2.34, 2.06, 1.8, 1.32, 1.04)):
    ax.text(8.45, y, txt, fontsize=fs, color=col, va='center', fontweight=fw)
ax.text(0.05, 0.3, f'Development round: new-unit splits 0–4 of {I0[4]} datasets (main values); retest round: splits 5–9 of {I1[4]} of those datasets. '
        'Means over datasets with 95% bootstrap intervals.', fontsize=6.2, color=soft, va='center')

# compact main-text table with every number drawn in the figure (same source)
def tcell(v, bf=False):
    return (f'$\\mathbf{{{fm(v)}}}$' if bf else f'${fm(v)}$').replace('−', '-')
def tci(v, bf=False):
    return (f'$\\mathbf{{[{fm(v[1])}, {fm(v[2])}]}}$' if bf else f'$[{fm(v[1])}, {fm(v[2])}]$').replace('−', '-')
memb = {}
for ln in A.table_rows('tab_interaction'):
    c = [x.strip() for x in ln.rstrip('\\ ').split('&')]
    m = re.match(r'Long-context members among five, (unit-withholding|random-row)', c[0])
    if m:
        memb['blocked' if m.group(1) == 'unit-withholding' else 'random'] = (c[1], c[2])
F = T['fact']; Iv = T['inter']
TL = [r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrlrrrl@{}}', r'\toprule',
      rf'& \multicolumn{{4}}{{c}}{{\textbf{{Development round, splits 0--4, {Iv[("0-4", "I")][4]} datasets}}}} & \multicolumn{{4}}{{c}}{{\textbf{{Retest round, splits 5--9, {Iv[("5-9", "I")][4]} datasets}}}} \\',
      r'\cmidrule(lr){2-5}\cmidrule(l){6-9}',
      r'\textbf{Term} & $\pi=\mathrm{random}$ & $\pi=\mathrm{unit}$ & unit$-$random & 95\% interval & $\pi=\mathrm{random}$ & $\pi=\mathrm{unit}$ & unit$-$random & 95\% interval \\', r'\midrule']
def row(label, key, sign=1, inter_key=None, bold=False):
    cells = []
    for r_i, b in enumerate(('0-4', '5-9')):
        d = bold and r_i == 0
        v = F[(b, key)]
        if inter_key is None:
            cells += [tcell(sign * v['random'][0], d), tcell(sign * v['blocked'][0], d), '$0$', '']
        elif inter_key == 'I':
            gam = (rf'$\mathbf{{\Gamma={fm(Iv[(b, "I")][0])}}}$').replace('−', '-')
            cells += [tcell(v['random'][0], d), tcell(v['blocked'][0], d), gam, tci(Iv[(b, 'I')], True)]
        else:
            cells += [tcell(sign * v['random'][0]), tcell(sign * v['blocked'][0]), tcell(Iv[(b, inter_key)][0]), tci(Iv[(b, inter_key)])]
    TL.append(label + ' & ' + ' & '.join(cells) + r' \\')
def ci_row(key, bold=False):
    cells = []
    for r_i, b in enumerate(('0-4', '5-9')):
        v = F[(b, key)]
        cells += [tci(v['random'], bold and r_i == 0), tci(v['blocked'], bold and r_i == 0), '', '']
    TL.append(r'\quad 95\% interval & ' + ' & '.join(cells) + r' \\')
row(r'Opportunity $G$', 'G', bold=True); ci_row('G', True)
row(r'Selection $-\Delta R_\pi$', 'dR', sign=-1, inter_key='regret')
row(r'Aggregation $\Delta B_\pi$', 'dB', inter_key='aggregation')
row(r'Realized $\Delta T_\pi$', 'dT', inter_key='I', bold=True); ci_row('dT', True)
mr0, mb0 = memb['random'][0], memb['blocked'][0]
TL.append(rf'Long-context members & \textbf{{{mr0}}} & \textbf{{{mb0}}} & & & {memb["random"][1]} & {memb["blocked"][1]} & & \\')
for b in ('0-4', '5-9'):
    assert abs((F[(b, 'dT')]['blocked'][0] - F[(b, 'dT')]['random'][0]) - Iv[(b, 'I')][0]) < 0.015, b
TL += [r'\bottomrule', r'\end{tabular*}']
(A.TAB / 'tab_factorial_results.tex').write_text('\n'.join(TL) + '\n')
save(fig, 'fig_factorial')

# ---- panel (b) of the same figure: interaction split into selection and aggregation terms, both rounds ----------
c_reg = '#8a77a8'
def est(v, p):  # noqa: E302  a term counts as established when its interval excludes zero and its Wilcoxon p < 0.05
    return (v[1] > 0 or v[2] < 0) and p < 0.05
fig, ax = plt.subplots(figsize=(7.0, 1.95))
for r, b in enumerate(('0-4', '5-9')):
    share, p_sel, p_agg = T['share'][b]; Iv = T['inter'][(b, 'I')]
    for k, (key, c, p) in enumerate((('regret', c_reg, p_sel), ('aggregation', c_agg, p_agg))):
        m, lo, hi = T['inter'][(b, key)][:3]; y = 3.4 - (r * 2.2 + k * .8)
        ax.barh(y, m, height=.55, color=c, alpha=.85 if est((m, lo, hi), p) else .4, edgecolor=c, lw=.6)
        ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt='none', ecolor=ink, elinewidth=.8)
        lab = 'selection' if key == 'regret' else 'aggregation'
        ax.text(hi + .15, y, f'{lab} {fm(m)} {ci(lo, hi)}, p = {p:.3f}' + ('  established' if est((m, lo, hi), p) else ''), va='center', fontsize=6.3, color=ink)
    rd_ = 'splits 0–4' if b == '0-4' else 'splits 5–9 (replication)'
    ax.text(-1.25, 3.4 - r * 2.2 - .4, f'{rd_}\n$\\Gamma$ = {fm(Iv[0])}\nselection share {share:.2f}', ha='right', va='center', fontsize=6.6, color=ink)
ax.axvline(0, color=grey, lw=.7); ax.set_yticks([]); ax.set_xlim(-1.2, 9.5); ax.set_ylim(.2, 3.9)
for s_ in ('top', 'right', 'left'):
    ax.spines[s_].set_visible(False)
ax.xaxis.grid(True, color=grid, lw=.6); ax.set_axisbelow(True)
ax.set_xlabel('Interaction term, macro-F1 points (95% interval); solid bar = interval excludes zero and Wilcoxon p < 0.05')
save(fig, 'fig_interaction_terms')

# ---- Visual B: decomposition against AutoGluon with TabPFN-3 ------------------------------------------------------
dec = []
for ln in A.table_rows('tab_decomposition'):
    c = [x.strip() for x in ln.rstrip('\\ ').split('&')]
    m = re.match(r'(All datasets|New units|Later periods) \(\$n=(\d+)\$\)', c[0])
    if m:
        sf = float(re.search(A.NUM, c[1]).group(1)); ah = float(re.search(A.NUM, c[2]).group(1)); tot = float(c[3].strip('$'))
        assert abs(sf + ah - tot) < 0.011, (m.group(1), sf, ah, tot)
        dec.append((m.group(1), int(m.group(2)), sf, ah, tot))
assert [d[0] for d in dec] == ['All datasets', 'New units', 'Later periods']
fig, ax = plt.subplots(figsize=(7.0, 2.25))
for i, (lab, n, sf, ah, tot) in enumerate(dec):
    y = len(dec) - 1 - i
    ax.barh(y, sf, height=.5, color=c_g, edgecolor='white', lw=1.5); ax.barh(y, ah, left=sf, height=.5, color=c_agg, edgecolor='white', lw=1.5)
    if sf >= .35:
        ax.text(sf / 2, y, f'{sf:+.2f}', ha='center', va='center', fontsize=6.8, color='white')
    ax.text(sf + ah / 2, y, f'{ah:+.2f}', ha='center', va='center', fontsize=7, color='white', fontweight='bold')
    ax.text(tot + .06, y, f'{fm(tot)}   added history {100 * ah / tot:.1f}% of the mean', va='center', fontsize=6.8, color=ink)
    ax.text(-.06, y, f'{lab} ($n$={n})', ha='right', va='center', fontsize=7.4, color=ink)
ax.set_xlim(0, max(d[4] for d in dec) * 1.62); ax.set_ylim(-.6, len(dec) - .4); ax.set_yticks([])
for s in ('top', 'right', 'left'):
    ax.spines[s].set_visible(False)
ax.xaxis.grid(True, color=grid, lw=.6); ax.set_axisbelow(True)
ax.set_xlabel('HiCLE minus AutoGluon with TabPFN-3, macro-F1 points (mean over datasets)')
h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (c_g, c_agg)]
ax.legend(h, ['Same-feature difference (short pool minus AutoGluon)', 'Added-history difference (four scales minus short pool)'],
          loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=6.8, handlelength=1, borderaxespad=0.1)
save(fig, 'fig_decomp_ag')

# column-width version: stacked columns per deployment group, legend below
c_sf, c_ah = '#b4cde6', '#3d855a'  # light blue against dark green: hue and lightness both differ
fig, ax = plt.subplots(figsize=(3.45, 2.6))
fig.subplots_adjust(left=.14, right=.98, top=.99, bottom=.135)
for i, (lab, n, sf, ah, tot) in enumerate(dec):
    ax.bar(i, sf, width=.55, color=c_sf, edgecolor='white', lw=1.2); ax.bar(i, ah, bottom=sf, width=.55, color=c_ah, edgecolor='white', lw=1.2)
    if sf >= .35:
        ax.text(i, sf / 2, f'{sf:+.2f}', ha='center', va='center', fontsize=5.8, color=ink)
    ax.text(i, sf + ah / 2, f'{ah:+.2f}', ha='center', va='center', fontsize=6.2, color='white', fontweight='bold')
    ax.text(i, tot + .06, fm(tot), ha='center', va='bottom', fontsize=6.2, color=ink)
ax.set_xticks(range(len(dec))); ax.set_xticklabels([f'{d[0].lower() if d[0] != "All datasets" else "every dataset"}\n({d[1]} datasets)' for d in dec], fontsize=6.0)
ax.tick_params(axis='x', length=0); ax.tick_params(axis='y', labelsize=6)
ax.set_xlim(-.6, len(dec) - .4); ax.set_ylim(0, max(d[4] for d in dec) * 1.42)
for s_ in ('top', 'right'):
    ax.spines[s_].set_visible(False)
ax.yaxis.grid(True, color=grid, lw=.6); ax.set_axisbelow(True)
ax.set_ylabel('HiCLE minus AutoGluon with TabPFN-3,\nmacro-F1 points (mean over datasets)', fontsize=6.0)
h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (c_sf, c_ah)]
ax.legend(h, ['same features: short pool minus AutoGluon', 'added history: four scales minus short pool'],
          loc='upper right', ncol=1, frameon=True, facecolor='white', edgecolor='#d5dade', framealpha=1, fancybox=False, fontsize=5.6, handlelength=1.6, handleheight=1.0, borderaxespad=.4)
fig.savefig(OUT / 'fig_decomp_ag_col.pdf'); fig.savefig(OUT / 'fig_decomp_ag_col_preview.png', dpi=200); plt.close(fig)  # no tight crop: same frame as the forest panel beside it

# ---- Visual C: performance landscape -----------------------------------------------------------------------------
main = {ln.split('&')[0].strip(): [c.strip() for c in ln.rstrip('\\ ').split('&')] for ln in A.table_rows('tab_main')}
def main_row(k):  # noqa: E302
    c = main[k]; lo, hi = map(float, re.findall(A.NUM, c[3])); return float(c[2].strip('$')), lo, hi, int(c[5]), int(c[1])
rd = lambda f, sub='all': {r['comparator']: r for r in csv.DictReader(open(A.EV / f)) if r['subset'] == sub}  # noqa: E731
deep = {**rd('deep_contrasts.csv'), **rd('deep_rnn_contrasts.csv')}; ker = rd('kernel_contrasts.csv'); roc = rd('rocket_contrasts.csv'); hc = rd('hc2_contrasts.csv')['hc2_contracted']
nets = [deep[f'{k}|hybrid'] for k in ('lstm', 'gru', 'bilstm', 'bigru', 'transformer')]
kern = [roc['minirocket_selected'], *(ker[f'{k}_selected'] for k in ('multirocket', 'hydra', 'hydramr'))]
assert all(r['n_datasets'] == '34' for r in nets + kern)
rows = [  # label, detail, kind, values
    ('AutoGluon + TabPFN-3', 'short-context features; 34 datasets', 'point', main_row('AutoGluon + TabPFN-3')),
    ('Multi-scale TabPFN fusion', 'inconclusive: interval includes zero; 34 datasets', 'inconclusive', main_row('Multi-scale TabPFN fusion')),
    ('Recurrent and Transformer networks', '5 architectures; 20 rows + short summaries; 3 seeds; 34 datasets', 'range', [float(r['mean']) for r in nets]),
    ('Convolution-kernel classifiers', '4 families selected by OOF F1; 20 rows; MiniRocket 3 seeds, others 1; 34 datasets', 'range', [float(r['mean']) for r in kern]),
    ('Contracted HIVE-COTE 2.0', f'one 10-minute configuration; 20 raw rows; 1 seed; {hc["n_datasets"]} datasets', 'point',
     (float(hc['mean']), float(hc['lo']), float(hc['hi']), int(hc['positive']), int(hc['n_datasets'])))]
fig, ax = plt.subplots(figsize=(7.0, 3.1)); n = len(rows)
for i, (lab, det, kind, v) in enumerate(rows):
    y = n - 1 - i
    if kind == 'range':
        lo, hi = min(v), max(v); ax.plot([lo, hi], [y, y], color=c_block, lw=7, alpha=.35, solid_capstyle='round')
        ax.scatter(v, [y] * len(v), s=10, color=c_block, zorder=3)
        txt = f'{r1(lo)} to {r1(hi)}, range over algorithms'; xt = hi + .4
    else:
        m, lo, hi, pos, nd = v; col = c_inc if kind == 'inconclusive' else c_block
        ax.plot([lo, hi], [y, y], color=col, lw=1.1); ax.scatter([m], [y], s=22, color=col, zorder=3)
        txt = f'{fm(m)} {ci(lo, hi)}, 95% interval'; xt = hi + .4
    tl = ax.text(-0.8, y + .4, lab, ha='left', va='center', fontsize=7.4, color=ink, fontweight='bold')
    ax.set_xlim(-1, 23.5); fig.canvas.draw()  # place the detail right after the measured end of the label
    x_end = ax.transData.inverted().transform((tl.get_window_extent().x1, 0))[0]
    ax.text(x_end, y + .4, f'   {det}', ha='left', va='center', fontsize=6.3, color=soft)
    ax.text(xt, y, txt.replace('-', '−'), va='center', fontsize=6.8, color=ink)
ax.axvline(0, color=grey, lw=.7); ax.set_xlim(-1, 23.5); ax.set_ylim(-.5, n - .2); ax.set_yticks([])
for s in ('top', 'right', 'left'):
    ax.spines[s].set_visible(False)
ax.xaxis.grid(True, color=grid, lw=.6); ax.set_axisbelow(True)
ax.set_xlabel('HiCLE minus comparator, macro-F1 points (mean over datasets)')
# single panel: no headline title
save(fig, 'fig_landscape')
print('written to', OUT)
