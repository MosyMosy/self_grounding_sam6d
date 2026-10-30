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
# \textwidth = 323.2 pt -> printed width 136 pt.  Font sizes are chosen in printed points.
PRINT_WIDTH_PT = 0.42 * 323.2
FIG_W, FIG_H = 5.0, 4.0                   # inches (was 10 x 6; text was 2-4 pt in print)
PT = FIG_W * 72 / PRINT_WIDTH_PT          # figure points per printed point

# Font sizes (printed: title 7.5 pt on two lines, ticks/legend 7 pt, bar values 7 pt)
title_fontsize = 7.5 * PT
label_fontsize = 7 * PT
tick_fontsize = 7 * PT

# Create the bar chart: six single bars, then the two YCB-V bars side by side under one tick
plt.figure(figsize=(FIG_W, FIG_H))
n = len(categories) - 2
bar_width = 0.4
x_main = list(range(n)) + [n - bar_width / 2]
w_main = [0.8] * n + [bar_width]
bars = plt.bar(x_main, values[:-1], width=w_main, color='blue', label='$\\tau_+$=0.6')
x_positions = [n + bar_width / 2]
plt.bar(x_positions, [values[-1]], width=bar_width, color='orange', label='$\\tau_+$=0.8')

# Add titles and labels
plt.title('Prompt Quality Ratio of Ours (SG)\nto the Full-Scene (SAM6D)', fontsize=title_fontsize)
plt.xlabel('Dataset', fontsize=label_fontsize)
# plt.ylabel('Self Grounding / Grid', fontsize=label_fontsize)

# Rotate x-axis labels for better visibility; one tick per dataset
plt.xticks(list(range(n + 1)), categories[:-1], rotation=45, fontsize=tick_fontsize)
plt.yticks(fontsize=tick_fontsize)
plt.ylim(0, 12.8)  # headroom so the 10.78 label clears the two-line title

# Add values on top of bars
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2, height, f'{height:.2f}', ha='center', va='bottom', fontsize=label_fontsize)

for i, pos in enumerate(x_positions):
    height = [values[-1]][i]
    # lifted slightly so it clears the neighbouring YCB-V (tau_+=0.6) label at print size
    plt.text(pos, height + 0.3, f'{height:.2f}', ha='center', va='bottom', fontsize=label_fontsize)

# Add legend
plt.legend(fontsize=label_fontsize, borderpad=0.3, labelspacing=0.3, handlelength=1.5, handletextpad=0.4)

# Show the plot
plt.tight_layout(pad=0.3)
plt.savefig(os.path.join(ROOT, "prompt_quality.pdf"))
