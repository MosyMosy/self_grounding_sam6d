"""Check that Main_fig_fixed.pdf differs from Main_fig.pdf only inside text boxes, the enlarged/replaced equation
images and the shapes redrawn on purpose (REDRAW in fix_main_fig_text.py).

Usage: <python with PyMuPDF+numpy> Code/lab/verify_main_fig_graphics.py
"""
import os
import numpy as np
import pymupdf

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
a = pymupdf.open(os.path.join(ROOT, "Main_fig.pdf"))[0]
b = pymupdf.open(os.path.join(ROOT, "Main_fig_fixed.pdf"))[0]
DPI = 144
z = DPI / 72


def arr(p):
    pm = p.get_pixmap(dpi=DPI)
    return np.frombuffer(pm.samples, np.uint8).reshape(pm.h, pm.w, pm.n).astype(int)


A, B = arr(a), arr(b)
m = np.zeros(A.shape[:2], bool)


def mark(r, pad=2):
    m[max(0, int((r[1] - pad) * z)):int((r[3] + pad) * z), max(0, int((r[0] - pad) * z)):int((r[2] + pad) * z)] = True


for pg in (a, b):
    for bl in pg.get_text("dict")["blocks"]:
        if bl["type"] == 0:
            for ln in bl["lines"]:
                for s in ln["spans"]:
                    mark(s["bbox"])
for r in [(726, 500, 778, 672), (774, 520, 852, 698)]:  # V/K/Q and QGroup images (enlarged on purpose)
    mark(r)
# replaced equation images (removed images and their LaTeX replacements)
for r in [(889, 560, 1118, 657), (624, 566, 690, 606), (1256, 566, 1320, 606), (230, 595, 282, 619),
          (1617, 387, 1661, 408)]:
    mark(r)
# redrawn panel-(a) shapes: decoder trapezoid, DINOv2 trapezoid, Labeling & Scoring box + arrowhead,
# and the shortened Sim -> tau_+ arrow shaft in panel (c)
# and the more opaque white band behind "DINOv2" in panel (c)
for r in [(460, 122, 512, 250), (856, 124, 968, 247), (973, 137, 1120, 230), (275, 605, 283, 611),
          (97, 588, 209, 626)]:
    mark(r)
d = np.abs(A - B).max(2)
bad = (d > 8) & ~m
print("pixels differing (>8/255) outside text and enlarged-image regions: %d of %d (max diff %d)"
      % (bad.sum(), (~m).sum(), d[~m].max()))
