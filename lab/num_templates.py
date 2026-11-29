"""Fig. B.2a: AP versus number of views |C| (full model, PBR templates). AP plotted in percent.

Usage: python Code/lab/num_templates.py   (writes num_templates.pdf next to main.tex)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import ScaledTranslation

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Data
datasets = ["LM-O", "T-LESS", "TUD-L", "IC-BIN", "ITODD", "HB", "YCB-V"]
template_counts = [1, 2, 4, 8, 16, 32, 42]
values = [
    [0.471, 0.472, 0.473, 0.472, 0.472, 0.472, 0.471],  # LM-O
    [0.462, 0.462, 0.463, 0.462, 0.460, 0.462, 0.462],  # T-LESS
    [0.584, 0.586, 0.583, 0.585, 0.586, 0.587, 0.586],  # TUD-L
    [0.278, 0.380, 0.377, 0.380, 0.378, 0.378, 0.379],  # IC-BIN
    [0.342, 0.355, 0.355, 0.349, 0.349, 0.352, 0.352],  # ITODD
    [0.560, 0.570, 0.568, 0.569, 0.573, 0.580, 0.576],  # HB
    [0.620, 0.619, 0.619, 0.619, 0.619, 0.617, 0.618],  # YCB-V
]

# AP as fraction (eval output) -> percent, as in the paper
values = [[round(100 * v, 1) for v in row] for row in values]

# Okabe-Ito colour-blind-safe palette (one colour per dataset)
custom_colors = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7"]

# Print geometry: main.tex places this plot at width=\linewidth inside a 0.56\linewidth subfigure,
# \textwidth = 324.36 pt -> printed width 181.6 pt.  Font sizes are chosen in printed points.
# FIG_H gives a printed height of ~109 pt, the height of the neighbouring panel (b), so the float does not grow.
PRINT_WIDTH_PT = 0.56 * 324.36
FIG_W, FIG_H = 6.0, 3.6                   # inches (was 12 x 6; text was 2-4 pt in print)
PT = FIG_W * 72 / PRINT_WIDTH_PT          # figure points per printed point

# Font sizes in printed points: axis labels 8.5 pt, ticks 8 pt, legend 7.5 pt (no in-plot title: the caption carries it)
label_fontsize = 8.5 * PT
legend_fontsize = 7.5 * PT
tick_fontsize = 8 * PT

# Plot with customizations
plt.figure(figsize=(FIG_W, FIG_H))
for i, dataset in enumerate(datasets):
    plt.plot(template_counts, values[i], marker='.', label=dataset, color=custom_colors[i], zorder=2)
    # Mark peak value
    peak_idx = values[i].index(max(values[i]))
    plt.scatter(template_counts[peak_idx], values[i][peak_idx], color="#FFD700", edgecolor="0.2", linewidth=0.5,
                marker='*', s=60, zorder=3)

# Add star legend entry only once
plt.scatter([], [], color="#FFD700", edgecolor="0.2", linewidth=0.5, marker='*', s=60, label="Peak value")

plt.xlabel(r"Number of views $|\mathbb{C}|$ (log scale)", fontsize=label_fontsize)
plt.ylabel("AP (%)", fontsize=label_fontsize)
# log2 axis: on a linear axis the labels 1, 2, 4, 8 collide at print size
plt.xscale("log", base=2)
plt.minorticks_off()
plt.xticks(template_counts, [str(c) for c in template_counts], fontsize=tick_fontsize)
plt.xlim(0.85, 49)
# 32 and 42 are 0.4 octave apart: left-align the "42" label so the two do not touch
for lab in plt.gca().get_xticklabels():
    if lab.get_text() == "42":
        lab.set_ha("left")
        lab.set_transform(lab.get_transform() + ScaledTranslation(2 * PT / 72, 0, plt.gcf().dpi_scale_trans))
plt.yticks(fontsize=tick_fontsize)
plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=legend_fontsize,
           handlelength=1.0, borderpad=0.3, labelspacing=0.25, handletextpad=0.3, borderaxespad=0.2)
plt.grid(alpha=0.5, zorder=1)
plt.tight_layout(pad=0.3)
plt.savefig(os.path.join(ROOT, "num_templates.pdf"))
