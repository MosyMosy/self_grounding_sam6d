"""Backbone cost of self-grounding (SG) attention at its operating point (Fig. SG_time_memory).

SG runs once per test image, on the scene resized to 532x714 (38x51 patch tokens), batch size 1, with the
pooled grounding information of the dataset's templates (detector.generate_foreground_prompt_sg). This
script measures exactly that call, DINOv2Descriptor.encode_full_size(image, g_info), with SG on
(g_info = pooled grounding of the 42 level-0 Pyrender templates, tau_G = sg_thresh) and SG off
(g_info = None, same model, same attention kernel: xFormers if installed, else torch scaled_dot_product_attention,
as in the round-20 runs), so the two arms differ only in the token
grouping. Real DINOv2 weights, real test images (N images evenly spaced over the sorted BOP test split list).

Per image and arm: wall-clock latency of one call (CUDA-synchronised) and peak memory allocated during
the call above the memory allocated before it (torch.cuda.max_memory_allocated after
reset_peak_memory_stats). The arms are interleaved (order alternates per image) after W warm-up calls each.

Usage: python lab/SG_benchmark_scene.py --dataset lmo --backbone dinov2_vitl14 --n 100 --out <tsv>
"""
import argparse
import csv
import glob
import os
import os.path as osp
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.append(osp.dirname(osp.dirname(osp.abspath(__file__))))
from model.dinov2 import CustomDINOv2_Self_Grounding  # noqa: E402

ROOT = os.environ.get("PRISMA_BOP_ROOT", "./data/prisma_bop") + "/BOP"


def test_images(dataset, n):
    split = {"lmo": "test", "tless": "test_primesense", "tudl": "test", "icbin": "test",
             "itodd": "test", "ycbv": "test", "hb": "test_primesense"}[dataset]
    files = sorted(glob.glob(osp.join(ROOT, dataset, split, "*", "rgb", "*.png")))
    if not files:
        files = sorted(glob.glob(osp.join(ROOT, dataset, split, "*", "gray", "*.tif")))
    step = max(1, len(files) // n)
    return files[::step][:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="lmo")
    ap.add_argument("--backbone", default="dinov2_vitl14")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--num_templates", type=int, default=42)
    ap.add_argument("--sg_thresh", type=float, default=0.7)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    torch.backends.cudnn.benchmark = False
    dev = "cuda"
    desc = CustomDINOv2_Self_Grounding(
        model_name=a.backbone, token_name="x_norm_clstoken", image_size=224, chunk_size=16,
        descriptor_width_size=640, checkpoint_dir="./checkpoints/dinov2/",
    )
    desc.model.to(dev).eval()
    for _, m in desc.named_modules():
        if m.__class__.__name__ in ["Attention", "MemEffAttention"]:
            setattr(m, "sg_threshold", a.sg_thresh)

    gpath = osp.join(ROOT, "templates_pyrender", a.dataset, f"grounding_info_{a.backbone}.pth")
    g = torch.load(gpath, map_location=dev)
    g = g[:, : a.num_templates].mean(dim=(0, 1)).unsqueeze(0)  # as in generate_foreground_prompt_sg

    files = test_images(a.dataset, a.n)
    imgs = []
    for f in files:
        im = Image.open(f).convert("RGB")
        imgs.append(desc.rgb_normalize(np.array(im)).unsqueeze(0))

    def call(x, g_info):
        x = x.to(dev)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = desc.encode_full_size(x, g_info=g_info)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000
        peak = (torch.cuda.max_memory_allocated() - before) / 2**20
        del out
        return dt, peak

    for i in range(a.warmup):
        call(imgs[i % len(imgs)], g)
        call(imgs[i % len(imgs)], None)

    rows = []
    for i, x in enumerate(imgs):
        order = [("sg", g), ("plain", None)] if i % 2 == 0 else [("plain", None), ("sg", g)]
        r = {"image": osp.relpath(files[i], ROOT)}
        for name, gi in order:
            r[f"{name}_ms"], r[f"{name}_mb"] = call(x, gi)
        rows.append(r)

    os.makedirs(osp.dirname(osp.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "plain_ms", "sg_ms", "plain_mb", "sg_mb"], delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    gpu = torch.cuda.get_device_name(0)
    for k in ["plain_ms", "sg_ms", "plain_mb", "sg_mb"]:
        v = np.array([r[k] for r in rows])
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        print(f"{a.dataset} {a.backbone} {k}: median {med:.2f} IQR [{q1:.2f}, {q3:.2f}] n={len(v)}")
    d = np.array([r["sg_ms"] - r["plain_ms"] for r in rows])
    print(f"paired sg-plain ms: median {np.median(d):.2f}; GPU {gpu}; torch {torch.__version__}; "
          f"input 532x714 (38x51 tokens), batch 1, tau_G={a.sg_thresh}")


if __name__ == "__main__":
    main()
