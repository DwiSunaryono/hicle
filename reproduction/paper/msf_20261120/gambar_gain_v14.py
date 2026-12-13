"""Figure 4: mean F1 gain of HiCLE over 21 comparators, one small panel per family (three rows each) on a common
zero-based axis, with a summary card. Layout: alternative A of two drafts; numbers come from the
same computation as gambar_gain_v7 (identical to the supplemental table). Title and reading notes live in the caption.
Usage: python gambar_gain_v14.py [output folder]"""
import sys
from pathlib import Path

from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle

_src = (Path(__file__).resolve().parent / "gambar_gain_v7.py").read_text()
exec(compile(_src[:_src.index("# Summary")], "gambar_gain_v7.py", "exec"))
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT

ACCENT = {"AutoGluon": "#2E8B87", "GRU": "#6F9A63", "LSTM": "#4F7F8C", "BiGRU": "#98A35E", "BiLSTM": "#B5876A",
          "Transformer": "#9A7FA0", "Selected by OOF F1": "#8A8270"}   # soft accents, distinct from the FDE blue and orange
INK, GRID = "#253A3B", "#E7EEEE"
TITLE = {"Selected by OOF F1": "Selected by OOF F1"}
SHORT = {"with TabPFN-3": "with TabPFN-3", "without TabPFN-3": "without TabPFN-3", "with blocked bagging": "blocked bagging",
         "20 previous rows": "20 rows", "160 previous rows": "160 rows", "20 previous rows with short-context features": "20 rows + context",
         "among 12 GRU and Transformer": "among 12", "among 18 LSTM, BiGRU and BiLSTM": "among 18", "among all 30 deep configurations": "among all 30"}


def darker(c, f=0.62):
    return tuple(f * v for v in to_rgb(c))


plt.rcParams.update({"font.size": 7, "axes.edgecolor": "#9AABA9", "axes.linewidth": 0.6, "pdf.fonttype": 42})
fig = plt.figure(figsize=(7.2, 3.6))
for g, (fam, cs) in enumerate(FAMILIES):
    col, row = g % 4, g // 4
    ax = fig.add_axes([0.012 + col * 0.248, 0.575 if row == 0 else 0.10, 0.222, 0.31])
    ax.set(xlim=(0, 17), ylim=(-0.48, 2.75)); ax.set_axisbelow(True); ax.xaxis.grid(True, color=GRID, lw=0.6)
    base = ACCENT[fam]
    for j, (b, name) in enumerate(cs):
        s = STATS[b]; yy = 2 - j; m = s["mean"]
        c = darker(base) if (fam not in ("AutoGluon", "Selected by OOF F1") and j == 2) else base
        ax.barh(yy, m, height=0.17, color=c, alpha=0.45, lw=0, zorder=2)
        ax.errorbar(m, yy, xerr=[[m - s["lo"]], [s["hi"] - m]], fmt="o", ms=3.2, mfc=c, mec="white", mew=0.4, ecolor=c, elinewidth=1.1, capsize=1.7, zorder=3)
        ax.text(0, yy + 0.24, SHORT[name], fontsize=6.6, color=INK, va="bottom")
        ax.text(17, yy + 0.24, f"{m:+.2f} | {s['positive']}/{s['n_datasets']}", fontsize=6.6, color=INK, ha="right", va="bottom",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.15))
    ax.set_yticks([]); ax.set_xticks([0, 4, 8, 12, 16]); ax.tick_params(axis="x", length=2, pad=2, labelsize=6.5)
    for sp in ("top", "left", "right"):
        ax.spines[sp].set_visible(False)
    ax.text(0, 1.06, TITLE.get(fam, fam), transform=ax.transAxes, fontsize=8, weight="bold", color=darker(base, 0.8))
    if row == 1 or col == 3:
        ax.set_xlabel("mean F1 gain (pp)", fontsize=6.5, labelpad=1)
ax = fig.add_axes([0.756, 0.10, 0.222, 0.31]); ax.axis("off")
ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor="#F0F6F5", edgecolor="#D3E3E0", lw=0.7))
lo_min = min(s["lo"] for s in STATS.values()); pos = sorted(s["positive"] for s in STATS.values())
for yy, txt, size, bold in [(0.82, "21 comparisons", 7.4, True), (0.62, "every 95% interval > 0", 7, False),
                           (0.44, f"smallest lower bound {lo_min:+.2f} pp", 7, False), (0.24, f"HiCLE higher on {pos[0]}–{pos[-1]} of 34", 7, True),
                           (0.07, "datasets per comparator", 7, False)]:
    ax.text(0.05, yy, txt, fontsize=size, color="#1F625F" if bold else INK, weight="bold" if bold else "normal", transform=ax.transAxes)
save(fig, "fig_gain_summary")
