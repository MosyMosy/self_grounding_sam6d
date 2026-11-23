"""Fig. B.2b: prompt-quality ratio PQ_r of SG to full-scene prompting (SAM6D) per BOP dataset.

YCB-V is shown twice (tau_+ = 0.6 default, tau_+ = 0.8 analysis only); the two bars are grouped
under one YCB-V tick and told apart by colour and legend.

Usage: python Code/lab/prompt_quality.py   (writes prompt_quality.pdf next to main.tex)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Data
categories = ["LM-O", "T-LESS", "TUD-L", "IC-BIN", "ITODD", "HB", "YCB-V", "YCB-V"]
values = [4.0900755, 5.797638016, 10.77779218, 3.80784144, 2.552189482, 3.8726881, 1.891268335, 3.115150895]

# Print geometry: main.tex places this plot at width=\linewidth inside a 0.42\linewidth subfigure,
# \textwidth = 324.36 pt -> printed width 136 pt.  Font sizes are chosen in printed points.
PRINT_WIDTH_PT = 0.42 * 324.36
FIG_W, FIG_H = 5.0, 4.0                   # inches (was 10 x 6; text was 2-4 pt in print)
PT = FIG_W * 72 / PRINT_WIDTH_PT          # figure points per printed point

# Font sizes in printed points: ticks, legend and axis labels 7.5 pt, bar values 7 pt
# (no in-plot title: the caption carries it)
label_fontsize = 7.5 * PT
tick_fontsize = 7.5 * PT
value_fontsize = 7 * PT

# Create the bar chart: six single bars, then the two YCB-V bars side by side under one tick
# (a small gap between the two YCB-V bars keeps their vertical value labels apart)
plt.figure(figsize=(FIG_W, FIG_H))
n = len(categories) - 2
bar_width = 0.38
ygap = 0.24
yc = n + 0.15  # YCB-V group centre, shifted right so its labels clear the HB value label
x_main = list(range(n)) + [yc - bar_width / 2 - ygap / 2]
w_main = [0.8] * n + [bar_width]
bars = plt.bar(x_main, values[:-1], width=w_main, color='blue', label='$\\tau_+$=0.6')
x_positions = [yc + bar_width / 2 + ygap / 2]
plt.bar(x_positions, [values[-1]], width=bar_width, color='orange', label='$\\tau_+$=0.8')

# Axis labels (no title; the caption names the quantity)
plt.xlabel('Dataset', fontsize=label_fontsize)
plt.ylabel('$PQ_r$', fontsize=label_fontsize)

# Rotate x-axis labels for better visibility; one tick per dataset
plt.xticks(list(range(n)) + [yc], categories[:-1], rotation=45, fontsize=tick_fontsize)
plt.yticks(fontsize=tick_fontsize)
plt.ylim(0, 12.3)  # headroom for the 10.78 label

# Add values on top of bars; the two narrow YCB-V bars get vertical labels (horizontal ones overlap at print size)
for k, bar in enumerate(bars):
    height = bar.get_height()
    vert = k == n
    plt.text(bar.get_x() + bar.get_width() / 2, height + (0.15 if vert else 0), f'{height:.2f}', ha='center',
             va='bottom', fontsize=value_fontsize, rotation=90 if vert else 0)

for i, pos in enumerate(x_positions):
    height = [values[-1]][i]
    plt.text(pos, height + 0.15, f'{height:.2f}', ha='center', va='bottom', fontsize=value_fontsize, rotation=90)

# Add legend
plt.legend(fontsize=label_fontsize, borderpad=0.3, labelspacing=0.3, handlelength=1.5, handletextpad=0.4)

# Show the plot
plt.tight_layout(pad=0.3)
plt.savefig(os.path.join(ROOT, "prompt_quality.pdf"))
