"""Fig. 6a (fig:sim_threshold): runtime and AP of the full model on LM-O versus the similarity threshold tau_+.

Printed at 0.62\\linewidth (201.1 pt) of the 576 pt wide figure, i.e. scale 0.349: font 23 -> 8.0 pt (labels),
21.5 -> 7.5 pt (ticks). Same colours, markers and printed font sizes as Fig. 6b (sg_threshold.py):
Time = blue squares, AP = vermillion circles (Okabe-Ito); dashed line = threshold used (tau_+ = 0.6).
Usage: python3 Code/lab/sim_threshold.py   (writes sim_threshold.pdf next to main.tex)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

similarity_thresholds = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
acc_values = [46.8, 46.8, 46.8, 46.9, 47.1, 46.3, 39.4]
times = [2.556, 2.256, 1.87, 1.369, 0.862, 0.605, 0.432]

font_size = 23
axis_size = 21.5
TIME_C, AP_C, SEL_C = "#0072B2", "#D55E00", "0.25"  # Okabe-Ito blue / vermillion; threshold line dark grey

plt.rcParams.update({"font.family": "DejaVu Sans"})
fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(8, 4))

ax1.plot(similarity_thresholds, times, marker="s", linestyle="-", color=TIME_C, lw=2.5, ms=9)
ax1.set_ylabel("Time (s)", color=TIME_C, fontsize=font_size)
ax1.axvline(0.6, color=SEL_C, linestyle="--", lw=2)
ax1.tick_params(axis="both", labelsize=axis_size)
ax1.tick_params(axis="y", labelcolor=TIME_C)
ax1.yaxis.set_major_formatter(StrMethodFormatter("{x:,.1f}"))
ax1.grid(True, color="0.85")

ax2.plot(similarity_thresholds, acc_values, marker="o", linestyle="-", color=AP_C, lw=2.5, ms=9)
ax2.set_xlabel(r"Similarity threshold $\tau_{+}$", fontsize=font_size)
ax2.set_ylabel("AP", color=AP_C, fontsize=font_size)
ax2.axvline(0.6, color=SEL_C, linestyle="--", lw=2)
ax2.tick_params(axis="both", labelsize=axis_size)
ax2.tick_params(axis="y", labelcolor=AP_C)
ax2.set_ylim(38, 48)
ax2.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
ax2.grid(True, color="0.85")

plt.tight_layout()
plt.savefig(os.path.join(ROOT, "sim_threshold.pdf"))
