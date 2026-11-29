"""Graphical abstract (graphicalabstract_fixed.pdf + graphicalabstract_fixed.png), Round 19 redesign.

The first-submission GA (graphicalabstract.pdf, 1992 x 796 pt) printed its text at 2.6-4.8 pt at the
13 cm width of the Elsevier GA box. This script redraws it at true print size (13 x 5.2 cm), so the font
sizes below are printed sizes (minimum 7 pt):
  * left: the three components (MPG, SG, CW) in one line each;
  * middle: prompt locations on the HB scene of Fig. 4 (panels 1, 3, 4 of prompt_compare_orig.png:
    full-scene prompts, MPG, MPG+SG);
  * right: mean AP versus runtime in the style of Fig. 1 (Code/lab/acc_time.py): same Table tab:bop_seg
    values, Okabe-Ito colours, log time axis, filled markers = timed by us on one A6000, hollow markers =
    published runtimes (other GPUs), square = adapter trained on templates. Marker size is constant here
    (Fig. 1 encodes AP/s by area; there is no room for a size key at this scale).
The CW bar inset of the old GA is dropped (its numbers are in Fig. B.4); Code/lab/fix_graphical_abstract.py
(typo fixes of the old layout) is superseded by this script.

Usage: python3 Code/lab/make_graphical_abstract.py   (matplotlib + Pillow; writes next to main.tex)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image

ROOT = os.environ.get("PRISMA_PAPER", ".")  # folder with prompt_compare_orig.png; outputs are written here
DST = os.path.join(ROOT, "graphicalabstract_fixed.pdf")
PNG = os.path.join(ROOT, "graphicalabstract_fixed.png")
SCENE = os.path.join(ROOT, "prompt_compare_orig.png")
PANELS = [(4, 620), (1254, 1870), (1879, 2496)]  # x ranges of panels 1, 3, 4 (rows 5..466)
ROWS = (5, 466)

CM = 1 / 2.54
W, H = 13.0 * CM, 5.2 * CM
FS = 7.5      # body text, printed pt
FS_T = 8.5    # title

# ---- data: identical to Code/lab/acc_time.py (mean AP and runtime of Table tab:bop_seg) ----
# name, mean AP, time [s], timed on our A6000?, marker, label offset (pt), ha
POINTS = [
    ("ZeroPose", 36.5, 3.82, False, "o", (0, 4), "center"),
    ("CNOS$^{\\mathrm{f}}$", 41.2, 0.22, False, "o", (5, 0), "left"),
    ("CNOS", 40.4, 1.85, False, "o", (0, 4), "center"),
    ("SAM6D$^{\\mathrm{f}}$", 44.8, 0.21, True, "o", (0, 4), "center"),
    ("SAM6D", 48.0, 2.32, True, "o", (5, 0), "left"),
    ("NIDS-Net", 44.8, 0.49, False, "o", (5, -1), "left"),
    ("NIDS-Net\nWA", 48.6, 0.48, False, "s", (-4, 0), "right"),
    ("Ours", 49.2, 0.77, True, "o", (4, 3), "left"),
]
COLORS = {"ZeroPose": "#999999", "CNOS": "#E69F00", "SAM6D": "#0072B2", "NIDS-Net": "#CC79A7",
          "Ours": "#D55E00"}


def colour(name):
    for k in ("NIDS-Net", "ZeroPose", "CNOS", "SAM6D", "Ours"):
        if name.startswith(k):
            return COLORS[k]


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FS, "mathtext.default": "regular"})
    fig = plt.figure(figsize=(W, H))
    # title band
    fig.patches.append(FancyBboxPatch((0, 0.865), 1, 0.135, boxstyle="square,pad=0", transform=fig.transFigure,
                                      facecolor="#4d4d4d", edgecolor="none"))
    fig.text(0.5, 0.932, "Prompting SAM from object models: fewer prompts, higher AP, faster",
             ha="center", va="center", fontsize=FS_T, color="white", weight="bold")

    # ---- left: components ----
    items = [("MPG", "prompts only on patches\nsimilar to the object model"),
             ("SG", "attention split into object\nand background groups"),
             ("CW", "mask score weighted by\nSAM confidence")]
    y = 0.80
    for i, (k, v) in enumerate(items):
        fig.text(0.012, y, f"{i + 1}  {k}", ha="left", va="top", fontsize=FS, weight="bold", color="#D55E00")
        fig.text(0.012, y - 0.085, v, ha="left", va="top", fontsize=FS, linespacing=1.05)
        y -= 0.265

    # ---- middle: prompt locations ----
    im = np.array(Image.open(SCENE).convert("RGB"))
    labels = ["full-scene\nprompts", "MPG", "MPG+SG"]
    x0, himg, gap = 0.335, 0.245, 0.03
    wimg = himg * H / W * (PANELS[0][1] - PANELS[0][0]) / (ROWS[1] - ROWS[0])
    for i, ((a, b), lab) in enumerate(zip(PANELS, labels)):
        top = 0.835 - i * (himg + gap)
        ax = fig.add_axes([x0, top - himg, wimg, himg])
        ax.imshow(im[ROWS[0]:ROWS[1], a:b])
        ax.set_axis_off()
        fig.text(x0 + wimg + 0.008, top - himg / 2, lab, ha="left", va="center", fontsize=FS, linespacing=1.05)

    # ---- right: AP vs runtime (Fig. 1 style) ----
    ax = fig.add_axes([0.640, 0.165, 0.350, 0.680])
    ax.set_xscale("log")
    for name, ap, t, timed, mk, off, ha in POINTS:
        c = colour(name)
        ax.scatter(t, ap, s=22 if mk == "o" else 20, marker=mk, zorder=3, facecolor=c if timed else "white",
                   edgecolor=c, linewidth=1.1)
        ax.annotate(name, (t, ap), xytext=off, textcoords="offset points", ha=ha,
                    va="bottom" if off[1] > 0 else ("top" if off[1] < 0 else "center"), fontsize=FS - 0.5,
                    zorder=4, linespacing=0.95)
    sam = [p for p in POINTS if p[0] == "SAM6D"][0]
    ours = [p for p in POINTS if p[0] == "Ours"][0]
    col = "#222222"
    ax.annotate("", xy=(ours[2], sam[1]), xytext=(sam[2], sam[1]),
                arrowprops=dict(arrowstyle="<|-|>,head_length=0.35,head_width=0.15", color=col, lw=0.6, shrinkA=3.5, shrinkB=0), zorder=2)
    ax.text(np.sqrt(ours[2] * sam[2]), sam[1] - 0.5, f"{sam[2] / ours[2]:.1f}$\\times$ faster", ha="center",
            va="top", fontsize=FS - 0.5, color=col)
    ax.annotate("", xy=(ours[2], sam[1]), xytext=(ours[2], ours[1]),
                arrowprops=dict(arrowstyle="<|-|>,head_length=0.35,head_width=0.15", color=col, lw=0.6, shrinkA=3.5, shrinkB=0), zorder=2)
    ax.text(ours[2] * 1.1, sam[1] + 0.3, f"+{ours[1] - sam[1]:.1f} AP", ha="left", va="bottom",
            fontsize=FS - 0.5, color=col)
    ax.set_xlabel("Runtime per image (s, log)", fontsize=FS, labelpad=1)
    ax.set_ylabel("Mean AP (7 BOP datasets)", fontsize=FS, labelpad=1)
    ax.set_xticks([0.2, 0.5, 1, 2, 4])
    ax.set_xticklabels(["0.2", "0.5", "1", "2", "4"])
    ax.minorticks_off()
    ax.set_xlim(0.12, 6.5)
    ax.set_ylim(34.5, 52.5)
    ax.set_yticks([36, 40, 44, 48, 52])
    ax.tick_params(labelsize=FS, length=2, pad=1)
    ax.grid(color="0.85", linestyle="--", linewidth=0.4, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    h = [Line2D([], [], marker="o", ls="", ms=4, mfc="0.35", mec="0.35", label="timed on our A6000"),
         Line2D([], [], marker="o", ls="", ms=4, mfc="white", mec="0.35", mew=1.0, label="published runtime")]
    ax.legend(handles=h, loc="lower left", fontsize=FS - 0.5, frameon=True, framealpha=1, edgecolor="0.8",
              handletextpad=0.1, borderpad=0.3, labelspacing=0.2, borderaxespad=0.2)

    fig.savefig(DST)
    fig.savefig(PNG, dpi=400)
    w, hh = Image.open(PNG).size
    print("wrote", DST, "and", PNG, "(%d x %d px)" % (w, hh))


if __name__ == "__main__":
    main()
