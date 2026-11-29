"""SUPERSEDED (Round 19) by Code/lab/make_graphical_abstract.py, which now writes graphicalabstract_fixed.pdf/.png.

Correct the graphical abstract (graphicalabstract.pdf -> graphicalabstract_fixed.pdf + PNG preview).

Changes (everything else, vector art and images, is kept as is):
  * text: "prompt's maks" -> "prompts' masks"; "This will result is" -> "This will result in";
    "The prompts" -> "the prompts"; "In Open-Vocabulary segmentation" -> "In promptable segmentation"
    (line re-centred); "Utilizing this model we have:" -> "Utilizing this model, we have:";
    "runs one time" -> "runs once".  Replaced spans are removed with a text-only redaction and re-set
    in Liberation Sans (metric-compatible with ArialMT) at the original size, colour and alignment.
  * accuracy/runtime inset (was a raster, xref 36): re-plotted in matplotlib with the data of
    Code/lab/acc_time.py (Table tab:bop_seg), drawn in the style of the old inset.
  * CW inset (was a raster, xref 35): re-plotted with the data of Code/lab/CW_plot.py and the
    correct group labels SAM6D / MPG / MPG+SG.
Both insets are embedded as vector PDF at the rectangles of the old images.

Usage: <python with PyMuPDF + matplotlib> Code/lab/fix_graphical_abstract.py
"""
import io
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pymupdf

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "graphicalabstract.pdf")
DST = os.path.join(ROOT, "graphicalabstract_fixed.pdf")
PNG = os.path.join(ROOT, "graphicalabstract_fixed.png")
FONT = "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"
ASC = 0.728 / 0.938  # PyMuPDF span bbox model for Arial: [baseline - ASC*s, baseline + (1-ASC)*s]

# (old span text, x0 of old span or None) -> (new text, alignment)
TEXT_FIXES = [
    (("prompt’s maks", None), ("prompts’ masks", "c")),
    (("run for each prompt. This will result is ", None), ("run for each prompt. This will result in", "c")),
    (("The prompts", None), ("the prompts", "l")),
    (("In Open-Vocabulary segmentation ", None), ("In promptable segmentation", "c")),
    (("for each object of interest. Utilizing this model we have:", None),
     ("for each object of interest. Utilizing this model, we have:", "c")),
    (("runs one ", None), ("runs once", "l")),
    (("time", 311), (None, None)),  # merged into "runs once"
]
# For centred lines, the trailing space of the old span is excluded from the centre.

SCATTER_XREF, CW_XREF = 36, 35

# ---- data: identical to Code/lab/acc_time.py (mean AP and runtime of Table tab:bop_seg) ----
POINTS = [  # name, AP, time [s], marker
    ("ZeroPose", 36.5, 3.82, "o"),
    ("CNOS", 40.4, 1.85, "o"),
    ("CNOS$^f$", 41.2, 0.22, "o"),
    ("SAM6D", 48.0, 2.32, "o"),
    ("NIDS-Net", 44.8, 0.49, "o"),
    ("NIDS-Net WA", 48.6, 0.48, "s"),
    ("SAM6D$^f$", 44.8, 0.21, "o"),
    ("Ours", 49.2, 0.77, "o"),
]
# colours of the old inset (sampled from its legend)
COLORS = {"ZeroPose": "#954b4c", "CNOS": "#c675ad", "CNOS$^f$": "#e6946e", "SAM6D": "#f5b673",
          "NIDS-Net": "#52c1f8", "NIDS-Net WA": "#1f8fc4", "SAM6D$^f$": "#7696d1", "Ours": "#71cbc9"}
# ---- data: identical to Code/lab/CW_plot.py ----
CW_VALUES = [48.0, 47.8, 48.5, 49.3, 48.4, 49.2]  # SAM6D, +CW, MPG, +CW, MPG+SG, +CW
CW_GROUPS = ["SAM6D", "MPG", "MPG+SG"]


def fig_to_pdf(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf")
    plt.close(fig)
    return pymupdf.open("pdf", buf.getvalue())


def scatter_inset(w_pt, h_pt):
    # canvas chosen so that, once scaled into the old 519 x 369 pt slot, text has the old inset's size
    W = 6.6
    fig, ax = plt.subplots(figsize=(W, W * h_pt / w_pt))
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    for name, ap, t, mk in POINTS:
        ax.scatter(t, ap, s=5.0 * ap / t, marker=mk, color=COLORS[name], alpha=0.8, edgecolor="0.3",
                   linewidth=0.6, label=name, zorder=3)
    sam = [p for p in POINTS if p[0] == "SAM6D"][0]
    ours = [p for p in POINTS if p[0] == "Ours"][0]
    col = "#16074c"
    ax.annotate("", xy=(ours[2], sam[1]), xytext=(sam[2], sam[1]),
                arrowprops=dict(arrowstyle="<->", color=col, lw=1.6), zorder=4)
    ax.text((ours[2] + sam[2]) / 2, sam[1] - 0.25, f"{sam[2] / ours[2]:.1f}× faster", ha="center", va="top",
            fontsize=16, color=col)
    ax.annotate("", xy=(ours[2], sam[1]), xytext=(ours[2], ours[1]),
                arrowprops=dict(arrowstyle="<->", color=col, lw=1.6), zorder=4)
    ax.text(ours[2] + 0.12, (sam[1] + ours[1]) / 2, f"+{ours[1] - sam[1]:.1f} AP", ha="left", va="center",
            fontsize=16, color=col)
    ax.set_xlim(0, 4.0)
    ax.set_ylim(35.8, 50.7)
    ax.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
    ax.set_yticks(range(36, 51, 2))
    ax.tick_params(labelsize=16)
    ax.set_ylabel("Average Precision", fontsize=19)
    ax.set_xlabel("Runtime per image (s)", fontsize=17)
    ax.grid(color="0.6", linestyle="--", linewidth=0.8, alpha=0.8)
    handles = [Line2D([], [], marker=mk, ls="", ms=10, mfc=COLORS[n], mec="0.3", alpha=0.8, label=n)
               for n, _, _, mk in POINTS]
    ax.legend(handles=handles, title="Methods", loc="upper right", fontsize=16, title_fontsize=16,
              framealpha=0.9, handletextpad=0.6, labelspacing=0.3)
    fig.tight_layout(pad=0.3)
    return fig_to_pdf(fig)


def cw_inset(w_pt, h_pt):
    W = 8.0  # CW_plot.py canvas width and font sizes
    fig = plt.figure(figsize=(W, W * h_pt / w_pt))
    text_font_size, value_font_size, bar_width = 18, 16, 0.20
    x = np.arange(3)
    v = CW_VALUES
    plt.bar(x - bar_width / 2, v[::2], width=bar_width, label="Without CW", color="#af4b91")
    plt.bar(x + bar_width / 2, v[1::2], width=bar_width, label="With CW", color="#41afaa")
    for y in np.arange(47, 50.1, 0.5):
        plt.axhline(y=y, color="gray", linestyle=":", linewidth=0.75, alpha=0.5)
    plt.ylabel("Average Precision", fontsize=text_font_size)
    plt.title("Effect of Confidence Weighting (CW) on Methods", fontsize=text_font_size)
    plt.xticks(x, CW_GROUPS, fontsize=text_font_size)
    plt.ylim(47, 50)
    for i, val in enumerate(v[::2]):
        plt.text(x[i] - bar_width / 2, val + 0.05, f"{val:.1f}", ha="center", fontsize=value_font_size)
    for i, val in enumerate(v[1::2]):
        plt.text(x[i] + bar_width / 2, val + 0.05, f"{val:.1f}", ha="center", fontsize=value_font_size)
    plt.legend(fontsize=text_font_size, loc="upper left")
    plt.tight_layout(pad=0.2)
    return fig_to_pdf(fig)


def find_span(page, text, x0):
    for b in page.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        for ln in b["lines"]:
            for s in ln["spans"]:
                if s["text"] == text and (x0 is None or abs(s["bbox"][0] - x0) < 3):
                    return s
    raise SystemExit("span not found: %r" % text)


def main():
    doc = pymupdf.open(SRC)
    page = doc[0]
    font = pymupdf.Font(fontfile=FONT)
    jobs = []
    for (old, x0), (new, align) in TEXT_FIXES:
        s = find_span(page, old, x0)
        jobs.append((s, new, align))
        r = pymupdf.Rect(s["bbox"])
        page.add_redact_annot(pymupdf.Rect(r.x0, r.y0 + 2, r.x1, r.y1 - 2))  # inner box: no neighbour overlap
    page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE,
                          graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                          text=pymupdf.PDF_REDACT_TEXT_REMOVE)
    page.insert_font(fontname="LSreg", fontfile=FONT)
    for s, new, align in jobs:
        if new is None:
            continue
        size = s["size"]
        x0, y0, x1, y1 = s["bbox"]
        base = s["origin"][1]
        w = font.text_length(new, fontsize=size)
        if align == "l":
            x = x0
        else:
            old_w = font.text_length(s["text"].rstrip(), fontsize=size)
            cx = x0 + old_w / 2
            x = cx - w / 2
        page.insert_text((x, base), new, fontsize=size, fontname="LSreg",
                         color=pymupdf.sRGB_to_pdf(s["color"]))
        print("%-62r %.1f pt at x=%.1f" % (new, size, x))
    # insets
    rects = {i["xref"]: pymupdf.Rect(i["bbox"]) for i in page.get_image_info(xrefs=True)}
    rs, rc = rects[SCATTER_XREF], rects[CW_XREF]
    page.delete_image(SCATTER_XREF)
    page.delete_image(CW_XREF)
    # the matplotlib figures carry an opaque white background, like the old rasters
    page.show_pdf_page(rs, scatter_inset(rs.width, rs.height), 0, keep_proportion=False)
    page.show_pdf_page(rc, cw_inset(rc.width, rc.height), 0, keep_proportion=False)
    doc.save(DST, garbage=3, deflate=True)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(2000 / page.rect.width, 2000 / page.rect.width))
    pix.save(PNG)
    print("scatter inset rect", rs, "CW inset rect", rc)
    print("wrote", DST, "and", PNG, "(%d x %d px)" % (pix.width, pix.height))


if __name__ == "__main__":
    main()
