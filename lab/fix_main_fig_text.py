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
   the cm matrix of their content-stream block (the Atten+- images cannot grow: they already
   fill the space between the two bracket images).

Printed scales (see crop_main_fig.py and main.tex widths): panels a and c x0.246, panel b x0.298.
Minimum Drawings-space sizes for >= 7.5 pt print: 31 pt (a, c), 25 pt (b).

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
    dict(src=["Encoder"], lines=["Encoder"], size=24, w="reg", anchor="c", rot=-90, center=(339.0, 186.0)),   # trapezoid limits
    dict(src=["Decoder"], lines=["Decoder"], size=22, w="reg", anchor="c", rot=90, center=(486.0, 185.5)),    # trapezoid limits
    dict(src=["Masks"], lines=["Masks"], size=23.5, w="reg", anchor="c", center=(549.5, 130.0)),  # SAM box edge / arrow
    # moved just right of the vertical confidence arrow (no room left of it at >= 26 pt)
    dict(src=["Confidence", "Score"], lines=["Confidence", "Score"], size=31, w="reg", anchor="c",
         center=(694.0, 268.0)),
    dict(src=["Prompt@295"], lines=["Prompt"], size=31, w="reg", anchor="c", center=(327.0, 292.5)),
    dict(src=["Semantic to Instance ", "Segmentation"], lines=["Semantic to Instance", "Segmentation"],
         size=29, w="reg", anchor="c", center=(977.5, 107.0), pitch=1.08),
    dict(src=["DINOv2@875"], lines=["DINOv2"], size=24, w="reg", anchor="c", center=(910.0, 186.0)),
    dict(src=["Labeling ", "&", "Scoring"], lines=["Labeling", "&", "Scoring"], size=22, w="reg",
         anchor="c", center=(1048.5, 186.0), pitch=1.12),
    dict(src=["a"], lines=[]),
    # ---------------- panel c (scale 0.246, min 31) ----------------
    dict(src=["MPG + SG"], lines=["MPG + SG"], size=31, w="bold", anchor="l"),
    dict(src=["DINOv2@118"], lines=["DINOv2"], size=29, w="reg", anchor="c", center=(153.5, 608.5)),  # band width
    dict(src=["Prompt@434"], lines=["Prompt"], size=31, w="reg", anchor="cb"),
    dict(src=["SG Attention layer"], lines=["SG Attention Layer"], size=31, w="bold", anchor="l"),
    dict(src=[","], lines=[","], size=37, w="reg", anchor="keep"),  # separator between the Atten terms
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
    for s in sp:
        page.add_redact_annot(s["bbox"])
    page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE,
                          graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                          text=pymupdf.PDF_REDACT_TEXT_REMOVE)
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
    doc.save(DST, garbage=3, deflate=True)
    for t, s, r in report:
        print("%-22s %5.1f pt  bbox=(%.0f,%.0f,%.0f,%.0f)" % (t, s, r.x0, r.y0, r.x1, r.y1))
    print("wrote", DST)


if __name__ == "__main__":
    main()
