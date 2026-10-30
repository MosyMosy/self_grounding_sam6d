"""Fig. 4 (prompt_compare.png): enlarge the unreadable Grounding-DINO box label in panel 2.

The original label "object (0.436)" is ~11 px tall in a 2500-px-wide image printed at \\textwidth
(323 pt) -> ~1.4 pt.  It is covered with pixels interpolated from the rows directly above and below
it (local background), and redrawn in the same red at ~7.5 pt printed size (58 px), with a thin dark
outline so it stays legible over the bright tray.  All other pixels are left untouched; a diff mask
is written for checking.

Reads prompt_compare_orig.png (created from prompt_compare.png on first run), writes prompt_compare.png.
Usage: python Code/lab/fix_prompt_compare_label.py
"""
import os
import shutil

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CUR = os.path.join(ROOT, "prompt_compare.png")
ORIG = os.path.join(ROOT, "prompt_compare_orig.png")
FONT = "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"
TEXT = "object (0.436)"          # read from the original at full resolution
LABEL = (711, 44, 787, 61)       # x0, y0, x1, y1 of the old label (inside the box, below its top edge)
COLOR = (220, 8, 20)             # red of the label / box (median of label core pixels: 171,6,15 anti-aliased)
TEXT_WIDTH_PT = 323.2            # \textwidth of main.tex (A4, 4.8 cm margins); figure is width=\linewidth
PRINT_PT = 7.5


def main(out_dir=None):
    if not os.path.exists(ORIG):
        shutil.copy(CUR, ORIG)
    im = Image.open(ORIG).convert("RGBA")
    a = np.array(im).astype(float)
    x0, y0, x1, y1 = LABEL
    top, bot = a[y0 - 1, x0:x1], a[y1, x0:x1]
    for k, y in enumerate(range(y0, y1)):
        t = (k + 1) / (y1 - y0 + 1)
        a[y, x0:x1] = (1 - t) * top + t * bot
    out = Image.fromarray(a.round().astype(np.uint8), "RGBA")
    px = PRINT_PT * im.width / TEXT_WIDTH_PT
    font = ImageFont.truetype(FONT, int(round(px)))
    d = ImageDraw.Draw(out)
    d.text((x0 + 4, y0 + 2), TEXT, font=font, fill=COLOR + (255,), stroke_width=2, stroke_fill=(10, 10, 25, 255))
    bbox = d.textbbox((x0 + 4, y0 + 2), TEXT, font=font, stroke_width=2)
    out.save(CUR)
    diff = np.abs(np.array(out).astype(int) - np.array(im).astype(int)).max(2) > 0
    ys, xs = np.where(diff)
    print("font %.0f px = %.1f pt printed; text bbox %s" % (px, PRINT_PT, bbox))
    print("changed pixels: %d, all inside x[%d,%d] y[%d,%d]" % (diff.sum(), xs.min(), xs.max(), ys.min(), ys.max()))
    if out_dir:
        Image.fromarray((diff * 255).astype(np.uint8)).save(os.path.join(out_dir, "prompt_compare_diffmask.png"))


if __name__ == "__main__":
    main(os.path.join(ROOT, "revision", "results", "figure_fixes"))
