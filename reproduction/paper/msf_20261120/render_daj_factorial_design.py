"""Design of the validation-expansion factorial on new units (Methods, Section 3.8): fold schemes and the four cells A-D.
Results of the factorial are reported in the Results tables and figures, so this figure carries no value.
Usage: python render_daj_factorial_design.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parent / '../outputs/figures'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'mathtext.fontset': 'dejavusans', 'font.size': 7})
ink = '#2b3a4a'; soft = '#6b7680'; line = '#d5dbe1'
c_rand, t_rand = '#b0705f', '#f3e3de'
c_unit, t_unit = '#4f7fa8', '#dde8f2'
c_fit = '#e9edf1'

fig, ax = plt.subplots(figsize=(7.2, 1.62)); ax.set_xlim(0, 12); ax.set_ylim(0, 2.7); ax.axis('off')
fig.subplots_adjust(left=0.005, right=0.995, bottom=0.01, top=0.99)

# (a) fold schemes: six units over time, validation cells shaded
ax.text(0.08, 2.58, '(a) Validation schemes', fontsize=7.2, color=ink, fontweight='bold', va='center')
rng_rows = [[1, 0, 0, 1, 0, 0, 0, 1, 0, 0], [0, 0, 1, 0, 0, 1, 0, 0, 0, 1], [0, 1, 0, 0, 0, 0, 1, 0, 1, 0],
            [1, 0, 0, 0, 1, 0, 0, 0, 0, 1], [0, 0, 0, 1, 0, 1, 0, 0, 1, 0], [0, 1, 0, 0, 1, 0, 0, 1, 0, 0]]
unit_rows = [[1 if u in (1, 4) else 0] * 10 for u in range(6)]
w, h = 0.17, 0.2
for x0, rows, col, tint, name, sub in ((0.55, rng_rows, c_rand, t_rand, 'Random-row folds', 'rows of one unit in fit and validation'),
                                      (3.0, unit_rows, c_unit, t_unit, 'Unit-withholding folds', 'whole units held out, as in deployment')):
    ax.text(x0 + 0.85, 2.3, name, ha='center', va='center', fontsize=6.6, color=col, fontweight='bold')
    ax.text(x0 + 0.85, 2.1, sub, ha='center', va='center', fontsize=5.4, color=soft)
    for u, row in enumerate(rows):
        y = 1.82 - u * 0.25
        for t, v in enumerate(row):
            ax.add_patch(Rectangle((x0 + t * w, y - h / 2), w * 0.86, h * 0.8, fc=tint if v else c_fit,
                                   ec=col if v else 'none', lw=0.5))
for u in range(6):
    ax.text(0.48, 1.82 - u * 0.25, f'unit {u + 1}', ha='right', va='center', fontsize=5.2, color=soft)
ax.annotate('', xy=(2.25, 0.2), xytext=(0.55, 0.2), arrowprops=dict(arrowstyle='-|>', color=soft, lw=0.6, mutation_scale=6))
ax.text(2.32, 0.2, 'time', ha='left', va='center', fontsize=5.2, color=soft)
for x, fc, ec, lab in ((3.0, c_fit, 'none', 'fit rows'), (3.9, '#ffffff', soft, 'validation rows')):
    ax.add_patch(Rectangle((x, 0.14), 0.14, 0.12, fc=fc, ec=ec, lw=0.5))
    ax.text(x + 0.2, 0.2, lab, va='center', fontsize=5.2, color=soft)
ax.plot([5.15, 5.15], [0.1, 2.62], color=line, lw=0.8)

# (b) 2x2 factorial
ax.text(5.4, 2.58, '(b) Factorial cells on new units', fontsize=7.2, color=ink, fontweight='bold', va='center')
cx = {0: 7.65, 1: 9.6}
ax.text(cx[0], 2.22, 'Short-context pool $P_0$\n7 candidates', ha='center', va='center', fontsize=6.2, color=ink, linespacing=1.1)
ax.text(cx[1], 2.22, 'Four-scale pool $P_1$\n28 candidates', ha='center', va='center', fontsize=6.2, color=ink, linespacing=1.1)
for y, col, tint, name, (l0, l1), d in ((1.55, c_rand, t_rand, 'Random-row', ('A', 'B'), r'$\Delta T_{\mathrm{random}}=B-A$'),
                                         (0.78, c_unit, t_unit, 'Unit-withholding', ('C', 'D'), r'$\Delta T_{\mathrm{unit}}=D-C$')):
    ax.text(5.45, y, name, ha='left', va='center', fontsize=6.4, color=col, fontweight='bold')
    for k, lab in ((0, l0), (1, l1)):
        ax.add_patch(FancyBboxPatch((cx[k] - 0.45, y - 0.24), 0.9, 0.48, boxstyle='round,pad=0.02,rounding_size=0.07',
                                    fc=tint, ec=col, lw=0.8))
        ax.text(cx[k], y, lab, ha='center', va='center', fontsize=9, color=col, fontweight='bold')
    ax.add_patch(FancyArrowPatch((cx[0] + 0.5, y), (cx[1] - 0.5, y), arrowstyle='-|>', mutation_scale=7, color=col, lw=0.9))
    ax.text((cx[0] + cx[1]) / 2, y + 0.06, d, ha='center', va='bottom', fontsize=5.3, color=col)
ax.plot([10.15, 10.25, 10.25, 10.15], [1.55, 1.55, 0.78, 0.78], color=ink, lw=0.7)
ax.text(10.35, 1.165, 'Interaction\n' + r'$\Gamma=\Delta T_{\mathrm{unit}}-\Delta T_{\mathrm{random}}$', ha='left', va='center',
        fontsize=5.6, color=ink, linespacing=1.3)
ax.text(8.6, 0.2, r'Opportunity $G=O(P_1)-O(P_0)$ is identical in both rows', ha='center', va='center', fontsize=5.8, color=soft)

for ext in ('pdf', 'png'):
    fig.savefig(OUT / f'fig_factorial_design.{ext}', dpi=240, facecolor='white')
print('ok')
