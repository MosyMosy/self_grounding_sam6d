"""Fig. SG_time_memory (Fig. 7a): backbone cost of SG attention at its operating point, scene level.

Data: revision/results/rev4/sg_scene_lmo_dinov2_vit{l,b}14.tsv, written by Code/lab/SG_benchmark_scene.py
(LM-O, 100 test images, 532x714 input = 38x51 patch tokens, batch 1, fp32, tau_G = 0.7, pooled grounding of
the 42 level-0 Pyrender templates, SG and plain arms interleaved per image after ten warm-up calls each;
RTX 5090, PyTorch 2.8.0+cu128; both arms use torch scaled_dot_product_attention, xFormers was not installed,
see the .log files). Per image: latency of one encode_full_size call (ms) and peak memory allocated during
the call above the memory allocated before it (MB, i.e. above the resident weights and the input).

Bars: median over the 100 images; whiskers: inter-quartile range. All numbers are computed here from the
TSVs; the medians are asserted against the summary lines that SG_benchmark_scene.py printed into the logs.
Supersedes Code/lab/SG_complexity_plot.py (224x224, batch 10, ViT-S/B/L/g), which is no longer in the paper.

Usage: python3 Code/lab/SG_scene_plot.py   (writes inference_memory_comparison.pdf next to main.tex)
"""
import csv
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.environ.get("PRISMA_PAPER", ".")  # where the figure PDF is written
RES = os.path.join(os.environ.get("PRISMA_RESULTS", "./results"), "rev4")  # SG_benchmark_scene.py --out results/rev4/sg_scene_lmo_<backbone>.tsv (and its .log)
MODELS = [("dinov2_vitb14", "ViT-B"), ("dinov2_vitl14", "ViT-L")]


def load(bb):
    with open(os.path.join(RES, f"sg_scene_lmo_{bb}.tsv")) as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    return {k: np.array([float(r[k]) for r in rows]) for k in ["plain_ms", "sg_ms", "plain_mb", "sg_mb"]}


def logged(bb):
    with open(os.path.join(RES, f"sg_scene_lmo_{bb}.log")) as f:
        txt = f.read()
    out = {k: float(v) for k, v in re.findall(r" (\w+_m[sb]): median ([\d.]+)", txt)}
    out["paired"] = float(re.search(r"paired sg-plain ms: median ([\d.]+)", txt).group(1))
    return out


def q(v):
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return med, q1, q3


data = {bb: load(bb) for bb, _ in MODELS}
for bb, short in MODELS:
    d, lg = data[bb], logged(bb)
    assert len(d["plain_ms"]) == 100, (bb, len(d["plain_ms"]))
    for k in ["plain_ms", "sg_ms", "plain_mb", "sg_mb"]:
        assert abs(q(d[k])[0] - lg[k]) < 0.006, (bb, k, q(d[k])[0], lg[k])
    paired = np.median(d["sg_ms"] - d["plain_ms"])
    assert abs(paired - lg["paired"]) < 0.006, (bb, paired, lg["paired"])
    for k in ["plain_ms", "sg_ms", "plain_mb", "sg_mb"]:
        m, a, b = q(d[k])
        print(f"{short} {k}: median {m:.2f} IQR [{a:.2f}, {b:.2f}]")
    print(f"{short} paired sg-plain ms: median {paired:.2f}; ratio of medians {q(d['sg_ms'])[0] / q(d['plain_ms'])[0]:.3f}")

FS = 13
plt.rcParams.update({"font.size": FS, "font.family": "DejaVu Sans"})
C_BASE, C_SG = "#0072B2", "#E69F00"  # Okabe-Ito

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.4, 3.3), sharex=True)
x = np.arange(len(MODELS))
w = 0.38
for ax, unit, ylab, fmt in [(ax1, "ms", "Latency (ms)", "{:.2f}"), (ax2, "mb", "Memory (MB)", "{:.2f}")]:
    for off, arm, col, lab in [(-w / 2, "plain", C_BASE, "DINOv2"), (w / 2, "sg", C_SG, "DINOv2 + SG")]:
        s = [q(data[bb][f"{arm}_{unit}"]) for bb, _ in MODELS]
        med = np.array([m for m, _, _ in s])
        err = np.array([[m - a for m, a, _ in s], [b - m for m, _, b in s]])
        ax.bar(x + off, med, w, color=col, label=lab, yerr=err, capsize=2, error_kw=dict(lw=0.8))
        for xi, m, t in zip(x + off, med, med + err[1]):
            ax.annotate(fmt.format(m), (xi, t), xytext=(0, 3), textcoords="offset points", ha="center",
                        va="bottom", fontsize=FS, rotation=90)
    ax.set_ylabel(ylab)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", color="0.8", lw=0.6)
    ax.set_axisbelow(True)
ax1.set_ylim(0, 1.55 * max(q(data[bb]["sg_ms"])[2] for bb, _ in MODELS))
ax2.set_ylim(0, 1.55 * max(q(data[bb]["plain_mb"])[2] for bb, _ in MODELS))
h, l = ax1.get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, fontsize=FS, frameon=False, handlelength=1.2, columnspacing=1.0,
           borderaxespad=0.1)
ax2.set_xticks(x)
ax2.set_xticklabels([short for _, short in MODELS])
fig.align_ylabels((ax1, ax2))
fig.tight_layout(pad=0.3, h_pad=0.6, rect=(0, 0, 1, 0.9))
fig.savefig(os.path.join(ROOT, "inference_memory_comparison.pdf"))
print("wrote", os.path.join(ROOT, "inference_memory_comparison.pdf"))
