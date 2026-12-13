"""Compact, high-contrast schematic of a five-row state window shifting by one observation.

The window holds the five rows before the decision row, as in trace_e.features.relation_state
(indices pos-w to pos-1); the decision row itself stays outside the window.

The external LaTeX caption supplies the interpretation; this drawing contains only
the two decision rows, their observation indices, the active window, and the
decision boundary. No experimental measurements are shown.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

OUT = Path(__file__).resolve().parents[1] / "outputs" / "figures"; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

INK = "#1f2d3d"
GREEN = "#1f6f4a"
RED = "#b03a2e"
EDGE = "#8c99a6"
WINDOW_FILL = "#dceee5"
CURRENT_FILL = "#b9ddc9"
FUTURE_FILL = "#f0f1f2"
FUTURE_INK = "#46525f"

fig, ax = plt.subplots(figsize=(7.8, 2.02))
ax.set(xlim=(-2.65, 10.75), ylim=(-0.10, 2.85))
ax.axis("off")

rows = [
    (2.02, 5, "Decision $t$"),
    (0.78, 6, "Decision $t+1$"),
]
box_w, box_h = 0.62, 0.48

for y, current, label in rows:
    ax.text(-2.55, y, label, ha="left", va="center", fontsize=10.5, color=INK)
    start = current - 5
    for k in range(11):
        active = start <= k < current
        future = k > current
        fill = CURRENT_FILL if k == current else (WINDOW_FILL if active else (FUTURE_FILL if future else "white"))
        ax.add_patch(Rectangle((k, y - box_h / 2), box_w, box_h,
                               facecolor=fill, edgecolor=EDGE, linewidth=0.8))
        ax.text(k + box_w / 2, y, str(k - 5), ha="center", va="center",
                fontsize=9.5, color=FUTURE_INK if future else INK)
    ax.add_patch(Rectangle((start - 0.06, y - box_h / 2 - 0.09),
                           (current - 1 - start) + box_w + 0.12, box_h + 0.18,
                           facecolor="none", edgecolor=GREEN, linewidth=2.2))
    boundary_x = current + box_w + 0.18
    ax.plot([boundary_x, boundary_x], [y - box_h / 2 - 0.17, y + box_h / 2 + 0.17],
            color=RED, linewidth=1.8)

arrow = FancyArrowPatch((5.55, 1.52), (6.55, 1.30),
                        arrowstyle="->", mutation_scale=14, linewidth=2.0,
                        color=GREEN)
ax.add_patch(arrow)
ax.text(6.72, 1.47, "next observation", ha="left", va="center",
        fontsize=9.2, color=INK)

fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
for ext in ("pdf", "svg", "png"):
    fig.savefig(OUT / f"fig_window_clear.{ext}", dpi=240, bbox_inches="tight", pad_inches=0.02)
plt.close(fig)
print("written", OUT / "fig_window_clear.pdf")
