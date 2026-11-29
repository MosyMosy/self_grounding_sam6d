"""Fig. 1 (fig:acc_time): mean AP versus runtime, values from Table tab:bop_seg.

Marker area (in pt^2 at the saved figure size) = AREA_PER_AP_PER_S * AP / runtime, i.e. proportional
to AP per second. Filled markers: timed by us on one NVIDIA RTX A6000 (reproduced SAM6D rows and ours).
Hollow markers: runtime taken from the original publication (other GPUs: NIDS-Net RTX A5000).
Circles: adaptation-free methods (NIDS-Net w/o adapter uses Grounding-DINO proposals).
Square: NIDS-Net WA, which trains an adapter on the template embeddings before inference (frozen backbone);
its published runtime (0.48 s, Table XIII of the NIDS-Net arXiv version) excludes that training.

Usage: python Code/lab/acc_time.py   (writes acc_time.pdf next to main.tex)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# name, mean AP, time [s], timed on our A6000?, marker, label offset (points), ha
# Mean AP and time columns of Table tab:bop_seg.
POINTS = [
    ("ZeroPose", 36.5, 3.82, False, "o", (0, 9), "center"),
    ("CNOS$^{\mathrm{f}}$", 41.2, 0.22, False, "o", (10, -2), "left"),
    ("CNOS", 40.4, 1.85, False, "o", (0, 8), "center"),
    ("SAM6D$^{\mathrm{f}}$", 44.8, 0.21, True, "o", (13, -3), "left"),
    ("SAM6D", 48.0, 2.32, True, "o", (0, 10), "center"),
    ("NIDS-Net", 44.8, 0.49, False, "o", (12, -3), "left"),  # right of marker: clear of the SAM6D$^{\mathrm{f}}$ label
    ("NIDS-Net WA", 48.6, 0.48, False, "s", (0, -11), "center"),
    ("Ours (MPG+SG+CW)", 49.2, 0.77, True, "o", (0, 9), "center"),
]
# Okabe-Ito colour-blind-safe palette
COLORS = {
    "ZeroPose": "#999999",
    "CNOS$^{\mathrm{f}}$": "#E69F00",
    "CNOS": "#E69F00",
    "SAM6D$^{\mathrm{f}}$": "#0072B2",
    "SAM6D": "#0072B2",
    "NIDS-Net": "#CC79A7",
    "NIDS-Net WA": "#CC79A7",
    "Ours (MPG+SG+CW)": "#D55E00",
}
AREA_PER_AP_PER_S = 2.0  # pt^2 per (AP point / s)
FS = 14

plt.rcParams.update({"font.size": FS, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(5.4, 3.9))
ax.set_xscale("log")

for name, ap, t, timed, mk, off, ha in POINTS:
    area = AREA_PER_AP_PER_S * ap / t
    c = COLORS[name]
    ax.scatter(t, ap, s=area, marker=mk, zorder=3,
               facecolor=c if timed else "white", edgecolor=c, linewidth=1.8,
               alpha=0.85 if timed else 1.0)
    ax.annotate(name, (t, ap), xytext=off, textcoords="offset points", ha=ha, va="bottom" if off[1] > 0 else "top",
                fontsize=FS - 1, zorder=4)

# SAM6D vs ours
sam = [p for p in POINTS if p[0] == "SAM6D"][0]
ours = [p for p in POINTS if p[0].startswith("Ours")][0]
col = "#222222"
ax.annotate("", xy=(ours[2], sam[1]), xytext=(sam[2], sam[1]),
            arrowprops=dict(arrowstyle="<->", color=col, lw=1.3), zorder=2)
ax.text(np.sqrt(ours[2] * sam[2]), sam[1] - 0.35, f"{sam[2] / ours[2]:.1f}$\\times$ faster", ha="center", va="top",
        fontsize=FS - 1, color=col)
# vertical arrow starts below the marker of ours (radius ~6 pt), thin heads so the 1.2-AP span stays legible
ax.annotate("", xy=(ours[2], sam[1]), xytext=(ours[2], ours[1]),
            arrowprops=dict(arrowstyle="<|-|>,head_length=0.25,head_width=0.15", color=col, lw=1.0,
                            shrinkA=4, shrinkB=0.5), zorder=2)
ax.text(ours[2] * 1.12, sam[1] + 0.25, f"+{ours[1] - sam[1]:.1f} AP", ha="left", va="bottom",
        fontsize=FS - 1, color=col)

ax.set_xlabel("Runtime per image (s, log scale)")
ax.set_ylabel("Mean AP (7 BOP datasets)")
ax.set_xticks([0.2, 0.5, 1, 2, 4])
ax.set_xticklabels(["0.2", "0.5", "1", "2", "4"])
ax.set_xlim(0.14, 6.0)
ax.set_ylim(35, 52.5)
ax.set_yticks([36, 40, 44, 48, 52])
ax.grid(color="0.8", linestyle="--", linewidth=0.6, zorder=0)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# legends: timing source / marker shape, and marker size
h_src = [
    Line2D([], [], marker="o", ls="", ms=8, mfc="0.35", mec="0.35", label="timed on our A6000"),
    Line2D([], [], marker="o", ls="", ms=8, mfc="white", mec="0.35", mew=1.6, label="published runtime"),
    Line2D([], [], marker="s", ls="", ms=8, mfc="white", mec="0.35", mew=1.6, label="adapter trained on templates"),
]
leg1 = ax.legend(handles=h_src, loc="lower left", fontsize=FS - 2, frameon=True, framealpha=0.95,
                 handletextpad=0.3, borderpad=0.4, labelspacing=0.3)
ax.add_artist(leg1)
h_size = [ax.scatter([], [], s=AREA_PER_AP_PER_S * v, marker="o", facecolor="none", edgecolor="0.35", lw=1.2,
                     label=f"{v}") for v in (20, 50, 200)]
ax.legend(handles=h_size, title="AP/s", loc="upper left", fontsize=FS - 2, title_fontsize=FS - 2,
          ncol=1, frameon=True, framealpha=0.95, handletextpad=0.2, borderpad=0.4, labelspacing=0.5)

fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(ROOT, "acc_time.pdf"))
