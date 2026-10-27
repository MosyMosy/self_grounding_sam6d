"""Fig. time_components: per-image runtime by stage, our full model versus SAM6D (A6000, Table tab:bop_seg).

Stage times (s/image) per dataset, as measured on one RTX A6000 for the main tables.
Stage boundaries follow Code/model/detector.py (inherited from SAM6D): "Proposals" = prompt generation, SAM mask
generation and DINOv2 descriptors of the proposals (proposal_stage_duration); "Semantic" = semantic
template matching (dino_stage_duration); "Scoring" = appearance and geometric scores, CW and NMS
(matching_stage_duration).

Usage: python Code/lab/time_components.py   (writes time_components.pdf next to main.tex)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

datasets = ["HB", "IC-BIN", "ITODD", "LM-O", "T-LESS", "TUD-L", "YCB-V"]
components = ["Proposals", "Semantic", "Scoring"]
# rows = datasets (order above), cols = components
our_times = np.array([
    [0.614, 0.085, 0.013],
    [0.683, 0.098, 0.014],
    [0.819, 0.058, 0.023],
    [0.753, 0.102, 0.018],
    [0.489, 0.072, 0.012],
    [0.462, 0.077, 0.009],
    [0.932, 0.096, 0.014],
])
sam6d_times = np.array([
    [2.445, 0.112, 0.020],
    [2.286, 0.099, 0.019],
    [2.413, 0.070, 0.027],
    [2.083, 0.106, 0.030],
    [2.147, 0.114, 0.026],
    [1.845, 0.100, 0.017],
    [2.150, 0.106, 0.018],
])
# BOP order as in the tables
order = [3, 4, 5, 1, 2, 0, 6]
datasets = [datasets[i] for i in order]
our_times, sam6d_times = our_times[order], sam6d_times[order]

FS = 13
plt.rcParams.update({"font.size": FS, "font.family": "DejaVu Sans", "hatch.linewidth": 0.6})
colors = ["#0072B2", "#E69F00", "#009E73"]  # Okabe-Ito
fig, ax = plt.subplots(figsize=(3.4, 3.3))
y = np.arange(len(datasets))[::-1]
h = 0.38
for times, off, hatch in [(our_times, h / 2, None), (sam6d_times, -h / 2, "///")]:
    left = np.zeros(len(datasets))
    for j, c in enumerate(colors):
        ax.barh(y + off, times[:, j], h, left=left, color=c, hatch=hatch, edgecolor="white", linewidth=0.3)
        left += times[:, j]
    for yi, tot in zip(y + off, left):
        ax.text(tot + 0.04, yi, f"{tot:.2f}", va="center", ha="left", fontsize=FS - 2)
ax.set_yticks(y)
ax.set_yticklabels(datasets)
ax.set_xlabel("Runtime per image (s)")
ax.set_xlim(0, 3.2)
ax.xaxis.grid(True, linestyle="--", color="0.8", lw=0.6)
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
handles = [Patch(facecolor=c, label=n) for c, n in zip(colors, components)]
handles += [Patch(facecolor="0.6", label="Ours"), Patch(facecolor="0.6", hatch="///", edgecolor="white", label="SAM6D")]
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.42, 1.29), ncol=3, fontsize=FS - 2, frameon=False,
          handlelength=1.1, columnspacing=0.7, handletextpad=0.3)
fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(ROOT, "time_components.pdf"))
print("mean total ours %.3f, SAM6D %.3f" % (our_times.sum(1).mean(), sam6d_times.sum(1).mean()))
print("mean proposal stage ours %.3f, SAM6D %.3f" % (our_times[:, 0].mean(), sam6d_times[:, 0].mean()))
print("mean semantic stage ours %.3f, SAM6D %.3f" % (our_times[:, 1].mean(), sam6d_times[:, 1].mean()))
