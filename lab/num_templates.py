"""Fig. B.2a: AP versus number of views |C| (full model, PBR templates). AP plotted in percent.

Usage: python Code/lab/num_templates.py   (writes num_templates.pdf next to main.tex)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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

# Custom color list for datasets
custom_colors = ["#FF0000", "#00FF00", "#0000FF", "#FF00FF", "#00FFFF", "#800080", "#FFA500"]

# Print geometry: main.tex places this plot at width=\linewidth inside a 0.56\linewidth subfigure,
# \textwidth = 323.2 pt -> printed width 181 pt.  Font sizes are chosen in printed points.
PRINT_WIDTH_PT = 0.56 * 323.2
FIG_W, FIG_H = 6.0, 3.3                   # inches (was 12 x 6; text was 2-4 pt in print)
PT = FIG_W * 72 / PRINT_WIDTH_PT          # figure points per printed point

# Font sizes for customization (printed sizes: title 8 pt, labels 7.5 pt, ticks/legend 7 pt)
title_fontsize = 8 * PT
label_fontsize = 7.5 * PT
legend_fontsize = 7 * PT
tick_fontsize = 7 * PT

# Plot with customizations
plt.figure(figsize=(FIG_W, FIG_H))
for i, dataset in enumerate(datasets):
    plt.plot(template_counts, values[i], marker='.', label=dataset, color=custom_colors[i], zorder=2)
    # Mark peak value
    peak_idx = values[i].index(max(values[i]))
    plt.scatter(template_counts[peak_idx], values[i][peak_idx], color="#FFD700", marker='*', s=150, zorder=3)

# Add star legend entry only once
plt.scatter([], [], color="#FFD700", marker='*', s=150, label="Peak Value")

plt.title("AP vs Number of views ($|C|$)", fontsize=title_fontsize)
plt.xlabel("Number of views ($|C|$)", fontsize=label_fontsize)
plt.ylabel("AP (%)", fontsize=label_fontsize)
# at print size the labels "1", "2", "4" collide on the linear axis: keep all tick marks, label 2 is omitted
plt.xticks(template_counts, [str(c) if c != 2 else "" for c in template_counts], fontsize=tick_fontsize)
plt.yticks(fontsize=tick_fontsize)
plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=legend_fontsize,
           handlelength=1.5, borderpad=0.3, labelspacing=0.3, handletextpad=0.4)
plt.grid(alpha=0.5, zorder=1)
plt.tight_layout(pad=0.3)
plt.savefig(os.path.join(ROOT, "num_templates.pdf"))
