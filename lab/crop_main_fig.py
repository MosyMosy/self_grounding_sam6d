"""Cut Main_fig.pdf (vector export of the pipeline drawing) into three vector panels.

Reads Main_fig_fixed.pdf (output of Code/lab/fix_main_fig_text.py: enlarged labels, panel letters
removed). Writes main_fig_a.pdf, main_fig_b.pdf (panel b + legend) and main_fig_c.pdf next to main.tex.
The letter text is removed upstream; the remaining black discs of the panel letters are covered by a rectangle in the
panel background colour (RGB 239,239,239), because the subfigure captions already provide (a)-(c).
All coordinates are PDF points of Main_fig.pdf (2113 x 782 pt, origin bottom-left), measured
from a 72-dpi rasterisation (1 px = 1 pt).

Usage: python Code/lab/crop_main_fig.py   (needs pdflatex; no GPU)
"""
import os
import shutil
import subprocess
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "Main_fig_fixed.pdf")  # text enlarged by fix_main_fig_text.py
W, H = 2113, 782

# name: (x0, y0, x1, y1) crop box, and list of (x0, y0, x1, y1) boxes to blank
PANELS = {
    "main_fig_a": ((5, 356, 1325, 779), [(1242, 376, 1309, 444)]),
    "main_fig_b": ((1329, 1, 2113, 779), [(2024, 248, 2092, 316)]),
    "main_fig_c": ((5, 1, 1325, 351), [(588, 28, 655, 96)]),
}

TEMPLATE = r"""\documentclass{article}
\usepackage{graphicx,tikz}
\usepackage[paperwidth=%(pw)fbp,paperheight=%(ph)fbp,margin=0pt]{geometry}
\pagestyle{empty}
\begin{document}\noindent
\begin{tikzpicture}[x=1bp,y=1bp,inner sep=0pt,outer sep=0pt]
\clip (0,0) rectangle (%(pw)f,%(ph)f);
\node[anchor=south west] at (%(ox)f,%(oy)f) {\includegraphics{%(src)s}};
%(masks)s
\end{tikzpicture}
\end{document}
"""


def main():
    tmp = tempfile.mkdtemp()
    shutil.copy(SRC, os.path.join(tmp, "src.pdf"))
    for name, ((x0, y0, x1, y1), masks) in PANELS.items():
        mask_cmds = "\n".join(
            r"\fill[fill={rgb,255:red,239;green,239;blue,239}] (%f,%f) rectangle (%f,%f);"
            % (a - x0, b - y0, c - x0, d - y0)
            for a, b, c, d in masks
        )
        tex = TEMPLATE % dict(pw=x1 - x0, ph=y1 - y0, ox=-x0, oy=-y0, src="src.pdf", masks=mask_cmds)
        with open(os.path.join(tmp, name + ".tex"), "w") as f:
            f.write(tex)
        subprocess.run(["pdflatex", "-interaction=nonstopmode", name + ".tex"], cwd=tmp,
                       check=True, stdout=subprocess.DEVNULL)
        shutil.copy(os.path.join(tmp, name + ".pdf"), os.path.join(ROOT, name + ".pdf"))
        print("wrote", os.path.join(ROOT, name + ".pdf"))


if __name__ == "__main__":
    main()
