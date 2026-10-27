"""Qualitative figure (fig:qualitative): masks of the full model (MPG+SG+CW, pooled ViT-L prototype) on several
BOP datasets, including failure cases. CPU only.

Predictions: Code/log/rev_pooled_r1/result_<ds>.json (Pyrender protocol, 42 level-0 views, run 1 of the
pooled control; RLE masks). Ground truth: BOP test split (mask_visib, visib_fract >= 0.1, as eval_bop_ap.py).

A detection is shown when its score is >= SCORE_THR. It is a true positive (TP) when its mask IoU with an
unmatched ground-truth instance of the same object is >= 0.5 (greedy, by descending score); otherwise it is
a false positive (FP). FPs whose mask overlaps a ground-truth instance of a *different* object with IoU >= 0.5
are "label confusions". Ground-truth instances without a TP are "missed" and drawn as dashed contours.

Usage:
  python Code/lab/qualitative_fig.py stats            # per-image statistics -> scratch JSON (for selection)
  python Code/lab/qualitative_fig.py render           # renders qualitative.pdf next to main.tex
"""
import json
import os
import os.path as osp
import sys
from collections import defaultdict

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

ROOT = osp.abspath(osp.join(osp.dirname(__file__), "..", ".."))
PRED_DIR = osp.join(ROOT, "Code", "log", "rev_pooled_r1")
BOP = os.environ.get("PRISMA_BOP_ROOT", "./data/prisma_bop") + "/BOP"
SCORE_THR = 0.4
IOU_THR = 0.5
STATS_OUT = osp.join(ROOT, "Code", "log", "revision_metrics", "qualitative_stats.json")
NAMES = {"lmo": "LM-O", "tless": "T-LESS", "tudl": "TUD-L", "icbin": "IC-BIN", "ycbv": "YCB-V"}


def split(ds):
    return "test_primesense" if ds in ("hb", "tless") else "test"


def load_preds(ds):
    with open(osp.join(PRED_DIR, f"result_{ds}.json")) as f:
        preds = json.load(f)
    per = defaultdict(list)
    for d in preds:
        per[(int(d["scene_id"]), int(d["image_id"]))].append(d)
    for k in per:
        per[k] = sorted(per[k], key=lambda d: -float(d["score"]))[:100]
    return per


def scene_meta(ds, scene_id):
    sd = osp.join(BOP, ds, split(ds), f"{scene_id:06d}")
    with open(osp.join(sd, "scene_gt.json")) as f:
        gt = json.load(f)
    with open(osp.join(sd, "scene_gt_info.json")) as f:
        info = json.load(f)
    return sd, gt, info


def load_gt(sd, gt, info, frame_id):
    out = []
    for idx, (ann, inf) in enumerate(zip(gt[str(frame_id)], info[str(frame_id)])):
        if float(inf["visib_fract"]) < 0.1:
            continue
        p = osp.join(sd, "mask_visib", f"{frame_id:06d}_{idx:06d}.png")
        if not osp.exists(p):
            continue
        m = np.array(Image.open(p))
        m = (m[..., 0] if m.ndim == 3 else m) > 0
        out.append(dict(obj=int(ann["obj_id"]), visib=float(inf["visib_fract"]), mask=m,
                        rle=mask_utils.encode(np.asfortranarray(m.astype(np.uint8)))))
    return out


def det_rle(d):
    r = d["segmentation"]
    if isinstance(r["counts"], str):
        r = {"size": r["size"], "counts": r["counts"].encode("utf-8")}
    return r


def match(dets, gts):
    """Greedy matching at IoU_THR among shown detections. Returns per-det labels and per-gt matched flags."""
    dets = [d for d in dets if float(d["score"]) >= SCORE_THR]
    if not dets:
        return [], [], [False] * len(gts)
    rles = [det_rle(d) for d in dets]
    ious = np.zeros((len(dets), len(gts)))
    if gts:
        ious = np.array(mask_utils.iou(rles, [g["rle"] for g in gts], [0] * len(gts))).reshape(len(dets), len(gts))
    matched = [False] * len(gts)
    labels = []
    for i, d in enumerate(dets):
        best, bj = -1, None
        for j, g in enumerate(gts):
            if not matched[j] and g["obj"] == int(d["category_id"]) and ious[i, j] > best:
                best, bj = ious[i, j], j
        if bj is not None and best >= IOU_THR:
            matched[bj] = True
            labels.append("tp")
        elif gts and ious[i].max() >= IOU_THR:
            labels.append("confusion")
        else:
            labels.append("fp")
    return dets, labels, matched


def stats():
    res = {}
    for ds in NAMES:
        per = load_preds(ds)
        cache = {}
        rows = []
        for (sc, fr), dets in per.items():
            if sc not in cache:
                cache[sc] = scene_meta(ds, sc)
            sd, gt, info = cache[sc]
            if str(fr) not in gt:
                continue
            gts = load_gt(sd, gt, info, fr)
            shown, labels, matched = match(dets, gts)
            rows.append(dict(scene=sc, frame=fr, n_gt=len(gts), tp=labels.count("tp"), fp=labels.count("fp"),
                             conf=labels.count("confusion"), missed=int(len(gts) - sum(matched)),
                             missed_visib=[round(g["visib"], 2) for g, m in zip(gts, matched) if not m],
                             missed_obj=[g["obj"] for g, m in zip(gts, matched) if not m]))
        tp = sum(r["tp"] for r in rows); fp = sum(r["fp"] + r["conf"] for r in rows); ng = sum(r["n_gt"] for r in rows)
        print(ds, "images", len(rows), "precision %.3f recall %.3f" % (tp / max(tp + fp, 1), tp / max(ng, 1)))
        res[ds] = rows
    os.makedirs(osp.dirname(STATS_OUT), exist_ok=True)
    with open(STATS_OUT, "w") as f:
        json.dump(res, f)


# Panels chosen from qualitative_stats.json (dataset, scene, frame, title, crop). crop="auto" crops to the
# union of ground-truth and shown masks (plus margin), expanded to a 4:3 box.
PANELS = [
    ("lmo", 2, 540, "(a) LM-O", "auto"),
    ("tless", 8, 238, "(b) T-LESS", "auto"),
    ("icbin", 2, 2, "(c) IC-BIN", "auto"),
    ("tless", 20, 11, "(d) T-LESS, failure", "auto"),
    ("ycbv", 59, 525, "(e) YCB-V, failure", "auto"),
    ("icbin", 1, 50, "(f) IC-BIN, failure", "auto"),
]


def auto_crop(masks, shape, margin=0.08):
    H, W = shape
    ys, xs = np.nonzero(np.any(np.stack(masks), 0))
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    w, h = (x1 - x0) * (1 + 2 * margin), (y1 - y0) * (1 + 2 * margin)
    w, h = max(w, h * 4 / 3), max(h, w * 3 / 4)
    w, h = min(w, W), min(h, H)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x0 = int(np.clip(cx - w / 2, 0, W - w)); y0 = int(np.clip(cy - h / 2, 0, H - h))
    return x0, y0, x0 + int(w), y0 + int(h)


def contour(mask):
    m = mask.astype(bool)
    e = np.zeros_like(m)
    e[1:-1, 1:-1] = m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
    return m & ~e


def render_panel(ax, ds, sc, fr, crop):
    import matplotlib.patheffects as pe
    per = load_preds(ds)
    sd, gt, info = scene_meta(ds, sc)
    gts = load_gt(sd, gt, info, fr)
    shown, labels, matched = match(per[(sc, fr)], gts)
    rgbp = osp.join(sd, "rgb", f"{fr:06d}.png")
    if not osp.exists(rgbp):
        rgbp = osp.join(sd, "rgb", f"{fr:06d}.jpg")
    img = np.array(Image.open(rgbp).convert("RGB")).astype(float) / 255.0
    col = {"tp": np.array([0.0, 0.45, 0.70]), "fp": np.array([0.84, 0.37, 0.0]),
           "confusion": np.array([0.80, 0.47, 0.65])}
    out = img * 0.75
    for d, lab in sorted(zip(shown, labels), key=lambda t: float(t[0]["score"])):
        m = mask_utils.decode(det_rle(d)).astype(bool)
        out[m] = 0.45 * out[m] + 0.55 * col[lab]
        out[contour(m)] = col[lab]
    for g, mt in zip(gts, matched):
        if not mt:
            c = contour(g["mask"])
            # dilate the contour by one pixel for visibility, dashed via a stripe pattern
            yy, xx = np.nonzero(c)
            keep = ((yy + xx) // 4) % 2 == 0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    y2 = np.clip(yy[keep] + dy, 0, c.shape[0] - 1)
                    x2 = np.clip(xx[keep] + dx, 0, c.shape[1] - 1)
                    out[y2, x2] = np.array([0.94, 0.89, 0.26])
    if crop == "auto":
        crop = auto_crop([g["mask"] for g in gts] + [mask_utils.decode(det_rle(d)).astype(bool) for d in shown],
                         img.shape[:2])
    if crop is not None:
        x0, y0, x1, y1 = crop
        out = out[y0:y1, x0:x1]
    ax.imshow(np.clip(out, 0, 1))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.5)
    return labels, matched, gts


def render():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    FS = 11.5
    plt.rcParams.update({"font.size": FS, "font.family": "DejaVu Sans"})
    ncol = 3
    nrow = int(np.ceil(len(PANELS) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.3, 1.78 * nrow + 0.4))
    for ax, (ds, sc, fr, title, crop) in zip(axes.ravel(), PANELS):
        labels, matched, gts = render_panel(ax, ds, sc, fr, crop)
        ax.set_title(title, fontsize=FS, pad=2)
        print(ds, sc, fr, "tp", labels.count("tp"), "fp", labels.count("fp"), "conf", labels.count("confusion"),
              "missed", [(g["obj"], round(g["visib"], 2)) for g, m in zip(gts, matched) if not m])
    for ax in axes.ravel()[len(PANELS):]:
        ax.axis("off")
    handles = [Patch(facecolor="#0072B2", label="correct"), Patch(facecolor="#D55E00", label="false positive"),
               Patch(facecolor="#CC79A7", label="wrong label"),
               Patch(facecolor="none", edgecolor="#F0E442", lw=1.5, ls="--", label="missed (GT)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=FS, frameon=False,
               bbox_to_anchor=(0.5, -0.01), handlelength=1.2, columnspacing=1.0)
    fig.tight_layout(pad=0.2, h_pad=0.4, w_pad=0.3, rect=(0, 0.07, 1, 1))
    fig.savefig(osp.join(ROOT, "qualitative.pdf"), dpi=220)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "stats":
        stats()
    else:
        render()
