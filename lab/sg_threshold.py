"""Fig. 6b (fig:sg_thresh): AP and runtime of MPG+SG on LM-O versus the grouping threshold tau_G.

Drawn at its printed width (\\linewidth = 324.4 pt = 4.5 in, no bbox cropping), so the font sizes are printed
sizes and match Fig. 6a (8.0 pt labels, 7.5 pt ticks). Same colours and markers as Fig. 6a: Time = blue
squares, AP = vermillion circles (Okabe-Ito); dashed line = value used (tau_G = 0.7).
Usage: python3 Code/lab/sg_threshold.py   (writes sg_threshold.pdf next to main.tex)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

sg_threshold = [0.2, 0.4, 0.6, 0.7, 0.8, 1]
AP = [45.8, 45.8, 46.2, 46.2, 46.3, 45.9]
time = [1.756, 1.395, 0.978, 0.88, 0.873, 1.239]

LABEL, TICK = 8.0, 7.5
TIME_C, AP_C, SEL_C = "#0072B2", "#D55E00", "0.25"

plt.rcParams.update({"font.family": "DejaVu Sans"})
fig, ax1 = plt.subplots(figsize=(4.5, 1.3))
ax1.plot(sg_threshold, AP, marker="o", color=AP_C, lw=1.0, ms=3.5, zorder=3)
ax1.set_xlabel(r"Grouping threshold $\tau_G$", fontsize=LABEL, labelpad=1)
ax1.set_ylabel("AP", color=AP_C, fontsize=LABEL)
ax1.tick_params(axis="y", labelcolor=AP_C, labelsize=TICK)
ax1.tick_params(axis="x", labelsize=TICK)
ax1.axvline(0.7, color=SEL_C, linestyle="--", lw=0.8)
ax1.grid(True, color="0.85", lw=0.5)

ax2 = ax1.twinx()
ax2.plot(sg_threshold, time, marker="s", color=TIME_C, lw=1.0, ms=3.5, zorder=3)
ax2.set_ylabel("Time (s)", color=TIME_C, fontsize=LABEL)
ax2.tick_params(axis="y", labelcolor=TIME_C, labelsize=TICK)

fig.tight_layout(pad=0.2)
plt.savefig(os.path.join(ROOT, "sg_threshold.pdf"), format="pdf")
