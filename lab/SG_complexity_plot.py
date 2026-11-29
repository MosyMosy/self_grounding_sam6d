"""SUPERSEDED (round 20): Fig. 7a is now drawn by Code/lab/SG_scene_plot.py from the scene-level benchmark.
This script is kept for the record and writes inference_memory_comparison_224x224.pdf, not the paper figure.

Former Fig. SG_time_memory: forward latency and peak forward memory of DINOv2 with and without SG attention.

Data: Code/model_performance.tsv, written by Code/lab/SG_complexity.py (input 10x3x224x224, ten warm-up
passes, then one timed pass; the whole measurement is repeated ten times per model).
Measured 2026-11-21 on an NVIDIA GeForce RTX 5090 (PyTorch 2.8.0+cu128, fp32); the earlier 2025-06 data
(GPU not recorded) is kept in Code/model_performance_2025-06_unknown_gpu.tsv.
Bars show the median over the ten repetitions and whiskers the inter-quartile range (the median is
robust to single cold-start outliers). Parameter counts are the ptflops counts logged in the same file.

Usage: python Code/lab/SG_complexity_plot.py   (writes inference_memory_comparison.pdf next to main.tex)
"""
import collections
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TSV = os.path.join(ROOT, "Code", "model_performance.tsv")

MODELS = [("vit_small", "ViT-S"), ("vit_base", "ViT-B"), ("vit_large", "ViT-L"), ("vit_giant2", "ViT-g")]

rows = collections.defaultdict(lambda: {"t": [], "m": [], "p": None})
with open(TSV) as f:
    for r in csv.DictReader(f, delimiter="\t"):
        d = rows[r["Model"]]
        d["t"].append(float(r["Inference Time (ms)"]))
        d["m"].append(float(r["Peak Memory (MB)"]))
        d["p"] = float(r["Parameters"].replace("M", "").strip())


def stats(v):
    v = np.asarray(v)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return med, med - q1, q3 - med


def fmt_params(p):
    return f"{p / 1000:.2f}B" if p >= 1000 else f"{p:.0f}M"


labels = [f"{short}\n{fmt_params(rows[k]['p'])}" for k, short in MODELS]
FS = 13
plt.rcParams.update({"font.size": FS, "font.family": "DejaVu Sans"})
C_BASE, C_SG = "#0072B2", "#E69F00"  # Okabe-Ito

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.4, 3.3), sharex=True)
x = np.arange(len(MODELS))
w = 0.38
for ax, key, ylab in [(ax1, "t", "Latency (ms)"), (ax2, "m", "Memory (MB)")]:
    for off, suffix, col, lab in [(-w / 2, "", C_BASE, "DINOv2"), (w / 2, "_g", C_SG, "DINOv2 + SG")]:
        s = [stats(rows[k + suffix][key]) for k, _ in MODELS]
        med = np.array([a for a, _, _ in s])
        err = np.array([[b for _, b, _ in s], [c for _, _, c in s]])
        bars = ax.bar(x + off, med, w, color=col, label=lab, yerr=err if key == "t" else None,
                      capsize=2, error_kw=dict(lw=0.8))
        top = med + err[1] if key == "t" else med  # place value labels above the upper whisker
        for xi, m, t in zip(x + off, med, top):
            ax.annotate(f"{m:.0f}", (xi, t), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                        fontsize=FS - 2, rotation=90)
    ax.set_ylabel(ylab)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", color="0.8", lw=0.6)
    ax.set_axisbelow(True)
ax1.set_ylim(0, 175)
ax2.set_ylim(0, 205)
ax1.legend(loc="upper left", fontsize=FS - 2, frameon=False, handlelength=1.2)
ax2.set_xticks(x)
ax2.set_xticklabels(labels)
fig.align_ylabels((ax1, ax2))
fig.tight_layout(pad=0.3, h_pad=0.6)
fig.savefig(os.path.join(ROOT, "Code", "inference_memory_comparison_224x224.pdf"))
for k, short in MODELS:
    print(short, rows[k]["p"], "lat %.1f -> %.1f ms" % (stats(rows[k]["t"])[0], stats(rows[k + "_g"]["t"])[0]),
          "mem %.2f -> %.2f MB" % (stats(rows[k]["m"])[0], stats(rows[k + "_g"]["m"])[0]))
