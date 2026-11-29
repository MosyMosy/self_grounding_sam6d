"""Mean SAM prompts and proposals per image (round-21 fp32 session, Pyrender level-0 templates) -> appendix table rows.

Inputs (variant v in sam6d, mpg, mpg_sg, full; dataset ds in the seven BOP core datasets):
  log/t7_<v>_fp32/result_<ds>_peakmem.tsv   per-image n_prompts (points passed to SAM) and n_proposals (masks after
                                            SAM filtering), logged by model/detector.py under PRISMA_PEAK_MEM=1
Only the fp32 runs are used; runtimes in these files are NOT reported (round-21 author decision (2)).
Per dataset: mean over the test images. Mean column: unweighted mean of the seven per-dataset means.

Usage (from Code/): python3 lab/prompt_counts_table.py [--out results/rev4/prompt_counts]
"""
import argparse
import csv
import json

import numpy as np

VARIANTS = [("sam6d", "SAM6D (grid)"), ("mpg", "MPG"), ("mpg_sg", "MPG+SG"), ("full", "MPG+SG+CW")]
DATASETS = [("lmo", "LM-O"), ("tless", "T-LESS"), ("tudl", "TUD-L"), ("icbin", "IC-BIN"), ("itodd", "ITODD"),
            ("hb", "HB"), ("ycbv", "YCB-V")]
N_IMAGES = {"lmo": 200, "tless": 1000, "tudl": 600, "icbin": 150, "itodd": 721, "hb": 300, "ycbv": 900}


def load(v, ds):
    rows = list(csv.DictReader(open(f"log/t7_{v}_fp32/result_{ds}_peakmem.tsv"), delimiter="\t"))
    assert len(rows) == N_IMAGES[ds], (v, ds, len(rows))
    p = np.array([int(r["n_prompts"]) for r in rows])
    q = np.array([int(r["n_proposals"]) for r in rows])
    assert (p >= 0).all() and (q >= 0).all(), (v, ds)
    key = [(int(r["scene_id"]), int(r["frame_id"])) for r in rows]
    return p, q, key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/rev4/prompt_counts")
    args = ap.parse_args()
    res, raw = {}, {}
    for v, _ in VARIANTS:
        for ds, _ in DATASETS:
            p, q, key = load(v, ds)
            raw[(v, ds)] = (p, q, key)
            res[f"{v}_{ds}"] = {"n_images": int(len(p)), "mean_prompts": float(p.mean()), "mean_proposals": float(q.mean())}
        for k in ("mean_prompts", "mean_proposals"):
            res[f"{v}_mean7"] = res.get(f"{v}_mean7", {})
            res[f"{v}_mean7"][k] = float(np.mean([res[f"{v}_{ds}"][k] for ds, _ in DATASETS]))
    for ds, _ in DATASETS:
        assert (raw[("sam6d", ds)][0] == 1024).all(), ds  # 32x32 grid on every image
        # CW only rescales scores, so MPG+SG and the full model issue the same prompts and proposals per image
        a, b = raw[("mpg_sg", ds)], raw[("full", ds)]
        da = dict(zip(a[2], zip(a[0], a[1])))
        db = dict(zip(b[2], zip(b[0], b[1])))
        assert da == db, ds

    lines = ["variant | " + " | ".join(n for _, n in DATASETS) + " | Mean   (mean prompts / mean proposals per image)"]
    for v, _ in VARIANTS:
        cells = [f"{res[f'{v}_{ds}']['mean_prompts']:.1f}/{res[f'{v}_{ds}']['mean_proposals']:.1f}" for ds, _ in DATASETS]
        m = res[f"{v}_mean7"]
        lines.append(f"{v} | " + " | ".join(cells) + f" | {m['mean_prompts']:.1f}/{m['mean_proposals']:.1f}")
    for v in ("mpg", "mpg_sg"):
        lines.append(f"{v} prompts / grid prompts (mean7): {res[f'{v}_mean7']['mean_prompts'] / 1024.0:.3f}")

    # LaTeX rows: Method & quantity & 7 datasets & Mean (MPG+SG and full share one row; asserted identical above)
    tex = []
    for v, name in [("sam6d", "SAM6D"), ("mpg", "MPG"), ("mpg_sg", "MPG+SG")]:
        for i, (k, lab) in enumerate([("mean_prompts", "Prompts"), ("mean_proposals", "Proposals")]):
            cells = [f"{res[f'{v}_{ds}'][k]:,.0f}".replace(",", "{,}") for ds, _ in DATASETS]
            cells.append(f"{res[f'{v}_mean7'][k]:,.0f}".replace(",", "{,}"))
            tex.append(" & ".join([name if i == 0 else "", lab] + cells) + r" \\")
        if v != "mpg_sg":
            tex.append(r"\addlinespace")
    with open(args.out + ".txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(args.out + "_rows.tex", "w") as f:
        f.write("\n".join(tex) + "\n")
    with open(args.out + ".json", "w") as f:
        json.dump(res, f, indent=1)
    print("\n".join(lines))
    print("\n".join(tex))


if __name__ == "__main__":
    main()
