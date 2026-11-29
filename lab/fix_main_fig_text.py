"""Enlarge the text labels of the pipeline drawing (Fig. 3) without touching its vector art or images.

Input : Main_fig.pdf        (Google Drawings vector export, 2113 x 782 pt, real text spans)
Output: Main_fig_fixed.pdf  (same page, same graphics; text layer re-inserted larger)

Steps
1. Every text span is removed with a redaction that removes text only
   (images=PDF_REDACT_IMAGE_NONE, graphics=PDF_REDACT_LINE_ART_NONE, no fill).
2. Each label is re-inserted with Liberation Sans (metric-compatible with Arial, the font of the
   original export) in the original colour, centred on its original centre (box titles and legend
   entries keep their original left edge), at the size given in LABELS.  Panel letters a/b/C are
   not re-inserted (the paper's subcaptions provide (a)-(c)).
3. The equation images of panel (c) (V/K/Q, QGroup) are enlarged about their centres by editing
   the cm matrix of their content-stream block.
4. Equation images that print below 7 pt are removed from the content stream (identified by position,
   because the same image is reused in several panels) and replaced by vector LaTeX snippets
   (pdflatex standalone, placed with show_pdf_page) at a known size: Atten_+-(Q,K,V) in the SG layer
   becomes A^i_+ / A^i_- (the symbols of Eqs. (sg_attn) in the text; the two full formulas printed at
   5.0-5.3 pt and cannot grow between the brackets), F_S^{i-1}, F_S^{i+1} (6.0 pt) and Sim (5.7 pt in c,
   6.9 pt in b) are re-set larger.
5. Three shapes of panel (a) are redrawn slightly larger so that their labels fit at >= 7 pt:
   the SAM decoder trapezoid, the DINOv2 trapezoid and the Labeling & Scoring box (same colours and
   stroke; the DINOv2 -> Labeling arrowhead and the decoder input ports are redrawn at the new edges).
   In panel (c) the shaft of the Sim -> tau_+ arrow is shortened by 5 pt to make room for "Sim".

Printed scales (see crop_main_fig.py; \textwidth = 324.36 pt): panels a and c x0.2457 (1320 pt wide at
\linewidth), panel b x0.298 (784 pt at 0.72\linewidth).
Minimum Drawings-space sizes for >= 7 pt print: 28.7 pt (a, c; measured scale 0.2449 in main.pdf), 23.5 pt (b).

Usage: <python with PyMuPDF> Code/lab/fix_main_fig_text.py
"""
import os
import re
import sys

import pymupdf

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "Main_fig.pdf")
DST = os.path.join(ROOT, "Main_fig_fixed.pdf")
FONT_DIR = "/usr/share/fonts/truetype/liberation2"
FONTS = {"reg": os.path.join(FONT_DIR, "LiberationSans-Regular.ttf"),
         "bold": os.path.join(FONT_DIR, "LiberationSans-Bold.ttf")}
# PyMuPDF's span bbox model for Arial: bbox = [baseline - 0.776 s, baseline + 0.224 s]
ASC = 0.728 / 0.938

# Each label: source span texts (merged), new text lines, size, weight, anchor, optional centre override
# anchor "c" = centred on original bbox centre; "l" = keep original left edge, centred vertically;
# "cb" = centred horizontally, keep original bottom.  rot = PyMuPDF rotate for vertical labels.
LABELS = [
    # ---------------- panel a (scale 0.246, min 31) ----------------
    dict(src=["MISUO Pipeline@234"], lines=["MISUO Pipeline"], size=31, w="bold", anchor="l"),
    dict(src=[" SAM"], lines=["SAM"], size=31, w="reg", anchor="c"),
    # Encoder: 28.7 pt fits along the tall (left) side of the encoder trapezoid
    dict(src=["Encoder"], lines=["Encoder"], size=28.7, w="reg", anchor="c", rot=-90, center=(332.5, 186.0)),
    # Decoder: inside the widened decoder trapezoid (REDRAW below)
    dict(src=["Decoder"], lines=["Decoder"], size=28.7, w="reg", anchor="c", rot=90, center=(487.5, 186.0)),
    # Masks: no room at 28.7 pt between the SAM box and the confidence arrow; moved above the crop icon,
    # between the confidence product and the mask stack
    dict(src=["Masks"], lines=["Masks"], size=28.7, w="reg", anchor="c", center=(650.0, 146.0)),
    # moved just right of the vertical confidence arrow (no room left of it at >= 26 pt)
    dict(src=["Confidence", "Score"], lines=["Confidence", "Score"], size=31, w="reg", anchor="c",
         center=(694.0, 268.0)),
    dict(src=["Prompt@295"], lines=["Prompt"], size=31, w="reg", anchor="c", center=(327.0, 292.5)),
    dict(src=["Semantic to Instance ", "Segmentation"], lines=["Semantic to Instance", "Segmentation"],
         size=29, w="reg", anchor="c", center=(977.5, 107.0), pitch=1.08),
    # DINOv2 and Labeling & Scoring: inside the enlarged trapezoid / box (REDRAW below)
    dict(src=["DINOv2@875"], lines=["DINOv2"], size=28.7, w="reg", anchor="c", center=(912.0, 186.0)),
    dict(src=["Labeling ", "&", "Scoring"], lines=["Labeling", "&", "Scoring"], size=28.7, w="reg",
         anchor="c", center=(1051.5, 183.0), pitch=0.98),
    dict(src=["a"], lines=[]),
    # ---------------- panel c (scale 0.246, min 31) ----------------
    dict(src=["MPG + SG"], lines=["MPG + SG"], size=31, w="bold", anchor="l"),
    dict(src=["DINOv2@118"], lines=["DINOv2"], size=29, w="reg", anchor="c", center=(153.5, 608.5)),  # band width
    dict(src=["Prompt@434"], lines=["Prompt"], size=31, w="reg", anchor="cb"),
    dict(src=["SG Attention layer"], lines=["SG Attention Layer"], size=31, w="bold", anchor="l"),
    dict(src=[","], lines=[]),  # separator between the Atten terms: now set with the A^i_+ snippet
    dict(src=["C"], lines=[]),
    # ---------------- panel b (scale 0.298, min 25) ----------------
    # legend entries: 24 pt (7.2 pt printed) -- at 25 pt 'False Positive Prompt' runs into the next icon
    dict(src=["MISUO Pipeline@1645"], lines=["MISUO Pipeline"], size=25, w="bold", anchor="c"),
    dict(src=["CW"], lines=["CW"], size=30, w="reg", anchor="c"),
    dict(src=["MPG"], lines=["MPG"], size=25, w="bold", anchor="l"),
    dict(src=["DINOv2@1497"], lines=["DINOv2"], size=25, w="reg", anchor="c"),
    dict(src=["Prompt@1543"], lines=["Prompt"], size=25, w="reg", anchor="l"),
    dict(src=["b"], lines=[]),
    dict(src=["Mask and Crop"], lines=["Mask and Crop"], size=24, w="reg", anchor="l"),
    dict(src=["Feed Forward layer"], lines=["Feed Forward Layer"], size=24, w="reg", anchor="l"),
    dict(src=["Add and Norm"], lines=["Add and Norm"], size=24, w="reg", anchor="l"),
    dict(src=["False Positive Prompt"], lines=["False Positive Prompt"], size=24, w="reg", anchor="l"),
    dict(src=["True Positive Prompt"], lines=["True Positive Prompt"], size=24, w="reg", anchor="l"),
    dict(src=["Attention Layer"], lines=["Attention Layer"], size=24, w="reg", anchor="l"),
    dict(src=["Foreground Object"], lines=["Foreground Object"], size=24, w="reg", anchor="l"),
    dict(src=["Background Objects"], lines=["Background Objects"], size=24, w="reg", anchor="l"),
]

# Equation images of panel (c): content-stream name -> scale about the centre of its clip box
IMAGE_SCALE = {"Image9": 1.15, "Image10": 1.15, "Image11": 1.15, "Image20": 1.12}

# Equation images removed and replaced by vector LaTeX snippets, identified by their bbox in Main_fig.pdf
# (the same image object is reused in several panels, so they are matched by position, not by name).
REMOVE_IMAGES = {
    "Atten+": (889, 570, 1118, 598),
    "Atten-": (889, 620, 1117, 647),
    "F_S^{i-1}": (627, 569, 679, 603),
    "F_S^{i+1}": (1262, 569, 1314, 602),
    "Sim (c)": (236, 597, 273, 614),
    "Sim (b)": (1621, 389, 1658, 406),
}
# snippet, font size in Drawings points, placement: ("c", cx, cy) centre of the TeX box, or ("lb", x0, y1)
# left/bottom of the TeX box.  Printed size = size x 0.2457 (a, c) or x 0.298 (b).
MATH = [
    # A^i_+ and A^i_- under the Q/K/V arrows (centre x 1029), the list comma set with A^i_+
    (r"$A^{i}_{+},$", 34.0, ("c", 1033.7, 583.5)),       # 8.4 pt printed (scripts 5.9 pt)
    (r"$A^{i}_{-}$", 34.0, ("c", 1029.0, 634.5)),
    # scripts are set at 78% of the base size (\DeclareMathSizes in SNIP_TEX) and i-1 / i+1 without binary-
    # operator spacing, so that the F labels fit their gaps with scripts >= 5.5 pt printed
    (r"$F^{i{-}1}_{S}$", 29.0, ("lb", 626.0, 604.0)),    # 7.1 pt, scripts 5.6 pt
    (r"$F^{i{+}1}_{S}$", 28.7, ("lb", 1258.5, 604.0)),   # 7.0 pt, scripts 5.5 pt
    (r"$\mathrm{Sim}$", 30.0, ("c", 257.5, 607.0)),      # 7.4 pt
    (r"$\mathrm{Sim}$", 25.0, ("c", 1639.2, 397.7)),     # 7.45 pt (panel b)
]
SNIP_TEX = r"""\documentclass[border=0pt,multi=snip]{standalone}
\usepackage{amsmath}
\DeclareMathSizes{10}{10}{7.8}{6}
\newenvironment{snip}{\ignorespaces}{\ignorespacesafterend}
\begin{document}
%s
\end{document}
"""

# Redrawn shapes of panel (a) (Drawings points, origin top-left).  Colours/stroke from Main_fig.pdf.
DEC_FILL = (0.43529412, 0.18823530, 0.36078432)
DINO_FILL = (0.54509807, 0.68235296, 0.92156863)
LAB_FILL = (0.21568628, 0.34117648, 0.56470591)
MPG_GREEN = (0x93 / 255, 0xC4 / 255, 0x7D / 255)
REDRAW = [
    # decoder trapezoid: was x 468-500 (left side y 147-224, right side 126-246)
    ("poly", [(462, 131), (510, 124), (510, 248), (462, 241)], DEC_FILL),
    ("port", (462.0, 160.4)), ("port", (462.0, 210.3)),
    # DINOv2 trapezoid: was x 862-959
    ("poly", [(858, 125.5), (966, 150.0), (966, 221.0), (858, 245.6)], DINO_FILL),
    # Labeling & Scoring box: was 1000-1097 x 146-225 (corner radius 8.9)
    ("rbox", (985, 139, 1118, 228), LAB_FILL),
    # arrowhead DINOv2 -> Labeling at the new box edge (old head at x 986-996 is now under the box)
    ("head", [(975.0, 182.2), (985.0, 185.9), (975.0, 189.6)]),
    # panel c: shorten the shaft of the Sim -> tau_+ arrow (was x 277.0-286.4 at y 607.9)
    ("cover", (276.3, 606.6, 281.5, 609.3), MPG_GREEN),
    # panel c: the white band behind "DINOv2" over the orange SG blocks made more opaque (contrast)
    ("band", (99.0, 590.0, 207.0, 624.0), (1, 1, 1)),
]


def remove_images(doc, page):
    """Drop the Do operator of the image occurrences listed in REMOVE_IMAGES (content order = image order)."""
    info = page.get_image_info(xrefs=True)
    xref = page.get_contents()[0]
    c = doc.xref_stream(xref).decode("latin1")
    dos = list(re.finditer(r"/(\w+)\nDo\n", c))
    if len(dos) != len(info):
        sys.exit("image/Do count mismatch: %d vs %d" % (len(dos), len(info)))
    drop = []
    for key, box in REMOVE_IMAGES.items():
        hit = [k for k, im in enumerate(info)
               if all(abs(a - b) < 2 for a, b in zip(im["bbox"], box))]
        if len(hit) != 1:
            sys.exit("image %s: %d matches" % (key, len(hit)))
        drop.append(hit[0])
        print("removed image", key, "(%s)" % dos[hit[0]].group(1))
    for k in sorted(drop, reverse=True):
        m = dos[k]
        c = c[:m.start()] + c[m.end():]
    doc.update_stream(xref, c.encode("latin1"))


def typeset_snippets():
    import shutil
    import subprocess
    import tempfile
    tmp = tempfile.mkdtemp()
    body = "\n".join(r"\begin{snip}%s\end{snip}" % t for t, _, _ in MATH)
    with open(os.path.join(tmp, "snip.tex"), "w") as f:
        f.write(SNIP_TEX % body)
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "snip.tex"], cwd=tmp, check=True,
                   stdout=subprocess.DEVNULL)
    out = pymupdf.open(os.path.join(tmp, "snip.pdf"))
    shutil.rmtree(tmp, ignore_errors=True)
    return out


def place_snippets(page, snip):
    rows = []
    for k, (tex, size, place) in enumerate(MATH):
        r = snip[k].rect
        s = size / 10.0          # snippets are set at 10 pt
        w, h = r.width * s, r.height * s
        if place[0] == "c":
            x0, y0 = place[1] - w / 2, place[2] - h / 2
        else:
            x0, y0 = place[1], place[2] - h
        rect = pymupdf.Rect(x0, y0, x0 + w, y0 + h)
        page.show_pdf_page(rect, snip, k)
        rows.append((tex, size, rect))
    return rows


def redraw_shapes(page):
    for item in REDRAW:
        kind = item[0]
        sh = page.new_shape()
        if kind == "poly":
            sh.draw_polyline(item[1] + [item[1][0]])
            sh.finish(color=(0, 0, 0), fill=item[2], width=0.75, closePath=True)
        elif kind == "port":
            sh.draw_circle(item[1], 1.2)
            sh.finish(color=(0, 0, 0), fill=DEC_FILL, width=0.75)
        elif kind == "rbox":
            x0, y0, x1, y1 = item[1]
            sh.draw_rect(pymupdf.Rect(item[1]), radius=8.9 / min(x1 - x0, y1 - y0))
            sh.finish(color=(0, 0, 0), fill=item[2], width=0.75)
        elif kind == "head":
            sh.draw_polyline(item[1] + [item[1][0]])
            sh.finish(color=(0, 0, 0), fill=(0, 0, 0), width=0.75, closePath=True)
        elif kind == "band":
            sh.draw_rect(pymupdf.Rect(item[1]))
            sh.finish(color=None, fill=item[2], fill_opacity=0.85, width=0)
        elif kind == "cover":
            sh.draw_rect(pymupdf.Rect(item[1]))
            sh.finish(color=None, fill=item[2], width=0)
        sh.commit()


def spans(page):
    out = []
    for b in page.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        for ln in b["lines"]:
            for s in ln["spans"]:
                out.append(dict(text=s["text"], bbox=pymupdf.Rect(s["bbox"]), size=s["size"],
                                color=s["color"], dir=ln["dir"]))
    return out


def match(spanlist, key):
    text, _, x = key.partition("@")
    c = [s for s in spanlist if s["text"] == text and (not x or abs(s["bbox"].x0 - float(x)) < 3)]
    if len(c) != 1:
        sys.exit("ambiguous/missing span %r: %d" % (key, len(c)))
    return c[0]


def scale_images(doc, page):
    xref = page.get_contents()[0]
    c = doc.xref_stream(xref).decode("latin1")
    num = r"(-?[\d.]+)\n"
    for name, s in IMAGE_SCALE.items():
        pat = re.compile(r"q\n" + num + num + r"m\n((?:-?[\d.]+\n-?[\d.]+\nl\n){3})h\nW\*\nn\nq\n"
                         r"((?:-?[\d.]+\n){6})cm\n/" + name + r"\nDo")
        def repl(m):
            xs = [float(m.group(1))] + [float(v) for v in m.group(3).split("\n")[0::3] if v]
            ys = [float(m.group(2))] + [float(v) for v in m.group(3).split("\n")[1::3] if v]
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            pre = "%g 0 0 %g %g %g cm\n" % (s, s, cx * (1 - s), cy * (1 - s))
            return "q\n" + pre + m.group(0)[2:]
        c, n = pat.subn(repl, c)
        print("scaled", name, "x%.2f" % s, "occurrences:", n)
    doc.update_stream(xref, c.encode("latin1"))


def main():
    doc = pymupdf.open(SRC)
    page = doc[0]
    sp = spans(page)
    jobs = []
    for lab in LABELS:
        srcs = [match(sp, k) for k in lab["src"]]
        jobs.append((lab, srcs))
    scale_images(doc, page)
    remove_images(doc, page)
    snip = typeset_snippets()
    for s in sp:
        page.add_redact_annot(s["bbox"])
    page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE,
                          graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                          text=pymupdf.PDF_REDACT_TEXT_REMOVE)
    redraw_shapes(page)
    fonts = {k: pymupdf.Font(fontfile=v) for k, v in FONTS.items()}
    for k, v in FONTS.items():
        page.insert_font(fontname="LS" + k, fontfile=v)
    report = []
    for lab, srcs in jobs:
        if not lab["lines"]:
            continue
        box = srcs[0]["bbox"]
        for s in srcs[1:]:
            box = box | s["bbox"]
        color = pymupdf.sRGB_to_pdf(srcs[0]["color"])
        size, f = lab["size"], fonts[lab["w"]]
        fname = "LS" + lab["w"]
        if lab["anchor"] == "keep":
            s0 = srcs[0]
            page.insert_text((s0["bbox"].x0, s0["bbox"].y0 + ASC * s0["size"]), lab["lines"][0],
                             fontsize=size, fontname=fname, color=color)
            continue
        rot = lab.get("rot", 0)
        pitch = lab.get("pitch", 1.1) * size
        n = len(lab["lines"])
        widths = [f.text_length(t, fontsize=size) for t in lab["lines"]]
        cx, cy = lab.get("center", ((box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2))
        cx += lab.get("dx", 0)
        if rot:
            L = widths[0]
            # text runs vertically; baseline offset across the run
            off = (ASC - 0.5) * size
            if rot == -90:   # reads top -> bottom, glyph tops face +x... baseline at x = cx - off
                pt = (cx - off, cy - L / 2)
            else:            # reads bottom -> top
                pt = (cx + off, cy + L / 2)
            page.insert_text(pt, lab["lines"][0], fontsize=size, fontname=fname, color=color, rotate=rot)
            report.append((lab["lines"][0], size, pymupdf.Rect(pt[0] - size / 2, cy - L / 2,
                                                                 pt[0] + size / 2, cy + L / 2)))
            continue
        if lab["anchor"] == "cb":
            cy = box.y1 - size / 2
        top_center = cy - (n - 1) * pitch / 2
        for i, (t, w) in enumerate(zip(lab["lines"], widths)):
            yc = top_center + i * pitch
            base = yc + (ASC - 0.5) * size
            x0 = box.x0 + lab.get("dx", 0) if lab["anchor"] == "l" else cx - w / 2
            page.insert_text((x0, base), t, fontsize=size, fontname=fname, color=color)
            report.append((t, size, pymupdf.Rect(x0, base - ASC * size, x0 + w, base + (1 - ASC) * size)))
    for t, size, r in place_snippets(page, snip):
        report.append((t, size, r))
    doc.save(DST, garbage=3, deflate=True)
    for t, s, r in report:
        print("%-22s %5.1f pt  bbox=(%.0f,%.0f,%.0f,%.0f)" % (t, s, r.x0, r.y0, r.x1, r.y1))
    print("wrote", DST)


if __name__ == "__main__":
    main()
