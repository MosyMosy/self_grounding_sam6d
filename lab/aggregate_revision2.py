"""Aggregate revision runs of lab/run_revision2.sh.

--mode level0 (round 3): level-0 templates (template_seed unset)
  --paired  folder with <dataset>.json from lab/paired_bootstrap.py with variants named
            full (= Code/log/rev_pooled_r1), sam6d, mpg, mpg_sg, present, absent, per_object
  --metrics folder with rev_pooled_r1_<ds>.json / rev3_<variant>_l0_<ds>.json (eval_bop_ap.py);
            used only to cross-check the point APs of the paired files.
  Output <out>.json / <out>.txt: AP per variant and dataset with 95% CI; paired differences
  with 95% CI and the fraction of replicates > 0; set means:
    ablation pairs over the 6 datasets, present/absent pairs over tless/tudl/itodd/ycbv (Delta4),
    per_object - full over lmo/tless/tudl/icbin. A set-mean CI averages the per-dataset replicate
    vectors index-wise (replicate r of every dataset uses default_rng(seed) of paired_bootstrap.py;
    images are resampled within each dataset), as in revision/results/controls_paired.

--mode seeds (default; round 2 seed runs)
Inputs
  --metrics  folder with rev2_<variant>_s<seed>_<dataset>.json from lab/eval_bop_ap.py
  --paired   folder with <dataset>.json from lab/paired_bootstrap.py (variants named
             <variant>_s<seed>, all scored on the same resampled image sets)
Outputs (<out>.json and <out>.txt)
  1. AP per variant and dataset: mean and sample std over the available seeds (n shown).
     "mean" column = average over the six locally scored datasets, computed per seed,
     then mean/std over seeds (only seeds with all six datasets).
  2. Paired differences (AP points) with 95% percentile bootstrap CIs:
     - per seed, from the replicate matrices of paired_bootstrap.py;
     - seed-averaged: per replicate, the difference averaged over the seeds available
       for both variants (image resampling shared across seeds, so this CI reflects
       image sampling for a fixed set of view subsets).
     The six-dataset mean averages per-dataset replicates (datasets resampled independently).
Nothing is computed for HB (no local ground truth).
"""
import argparse
import glob
import json
import os
import os.path as osp
import re
from collections import defaultdict

import numpy as np

DATASETS = ["lmo", "tless", "tudl", "icbin", "itodd", "ycbv"]
VARIANTS = ["sam6d", "mpg", "mpg_sg", "full", "present", "absent"]
PAIRS = [
    ("mpg", "sam6d"),
    ("mpg_sg", "mpg"),
    ("full", "mpg_sg"),
    ("full", "sam6d"),
    ("mpg_sg", "sam6d"),
    ("full", "mpg"),
    ("present", "absent"),
    ("present", "full"),
    ("absent", "full"),
]
NAME = re.compile(r"^rev2_(?P<v>.+)_s(?P<s>\d+)_(?P<d>[a-z]+)\.json$")


def ci(x):
    return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]


L0_VARIANTS = ["sam6d", "mpg", "mpg_sg", "full", "present", "absent", "per_object"]
PA_DATASETS = ["tless", "tudl", "itodd", "ycbv"]
PO_DATASETS = ["lmo", "tless", "tudl", "icbin"]
NO_ITODD = [d for d in DATASETS if d != "itodd"]  # Delta5 of App. B.7 (ITODD ground truth is rebuilt)
# (a, b, dataset set used for the mean, label of the mean)
L0_PAIRS = [
    ("full", "sam6d", DATASETS, "mean6"),
    ("mpg", "sam6d", DATASETS, "mean6"),
    ("mpg_sg", "mpg", DATASETS, "mean6"),
    ("full", "mpg_sg", DATASETS, "mean6"),
    ("mpg_sg", "sam6d", DATASETS, "mean6"),
    ("full", "mpg", DATASETS, "mean6"),
    ("present", "full", PA_DATASETS, "delta4"),
    ("absent", "full", PA_DATASETS, "delta4"),
    ("present", "absent", PA_DATASETS, "delta4"),
    ("per_object", "full", PO_DATASETS, "mean4po"),
    ("per_object", "full", DATASETS, "mean6"),
    ("per_object", "full", NO_ITODD, "mean5"),
]
L0_FULL_EXP = "rev_pooled_r1"


def fmt_ci(p, c):
    return f"{p:.1f} [{c[0]:.1f}, {c[1]:.1f}]"


def fmt_dci(p, c):
    return f"{p:+.2f} [{c[0]:+.2f}, {c[1]:+.2f}]"


def level0(args):
    data = {}
    for d in DATASETS:
        path = osp.join(args.paired, f"{d}.json")
        if not osp.exists(path):
            continue
        with open(path) as f:
            js = json.load(f)
        data[d] = {
            "n_images": js["n_images"],
            "n_bootstrap": js["n_bootstrap"],
            "seed": js["seed"],
            "point": {k: 100.0 * v["ap"] for k, v in js["variants"].items()},
            "path": {k: v["path"] for k, v in js["variants"].items()},
            "rep": {k: 100.0 * np.asarray(r) for k, r in js["replicates"].items()},
        }
    if not data:
        print("level0: no paired files in", args.paired)
        return

    # AP per variant (+ cross-check with eval_bop_ap.py metric files)
    ap_tab, checks = {}, []
    for v in L0_VARIANTS:
        row = {}
        for d, dd in data.items():
            if v not in dd["point"]:
                continue
            row[d] = {"ap": dd["point"][v], "ci95": ci(dd["rep"][v]), "pred": dd["path"][v]}
            exp = L0_FULL_EXP if v == "full" else f"rev3_{v}_l0"
            mpath = osp.join(args.metrics, f"{exp}_{d}.json")
            if osp.exists(mpath):
                with open(mpath) as f:
                    m = 100.0 * json.load(f)["ap"]
                row[d]["ap_eval_bop_ap"] = m
                if abs(m - dd["point"][v]) > 1e-6:
                    checks.append(f"MISMATCH {v} {d}: paired {dd['point'][v]:.4f} vs {mpath} {m:.4f}")
        for dset, label in ((DATASETS, "mean6"), (PA_DATASETS, "delta4"), (PO_DATASETS, "mean4po"), (NO_ITODD, "mean5")):
            if all(d in row for d in dset):
                r = np.mean([data[d]["rep"][v] for d in dset], axis=0)
                row[label] = {"ap": float(np.mean([row[d]["ap"] for d in dset])), "ci95": ci(r), "datasets": dset}
        if row:
            ap_tab[v] = row

    diffs = {}
    for a, b, dset, label in L0_PAIRS:
        entry = {}
        for d, dd in data.items():
            if a in dd["point"] and b in dd["point"]:
                r = dd["rep"][a] - dd["rep"][b]
                entry[d] = {"diff": dd["point"][a] - dd["point"][b], "ci95": ci(r),
                            "frac_gt0": float(np.mean(r > 0))}
        if all(d in entry for d in dset):
            r = np.mean([data[d]["rep"][a] - data[d]["rep"][b] for d in dset], axis=0)
            entry[label] = {"diff": float(np.mean([entry[d]["diff"] for d in dset])), "ci95": ci(r),
                            "frac_gt0": float(np.mean(r > 0)), "datasets": dset}
        if entry:
            diffs.setdefault(f"{a} - {b}", {}).update(entry)

    meta = {d: {k: data[d][k] for k in ("n_images", "n_bootstrap", "seed")} for d in data}
    out = {"protocol": "Pyrender level-0 templates (template_seed unset), local eval_bop_ap.py AP; "
                       "full = Code/log/rev_pooled_r1",
           "datasets": meta, "ap": ap_tab, "paired_diff": diffs, "checks": checks}
    os.makedirs(osp.dirname(args.out) or ".", exist_ok=True)
    with open(args.out + ".json", "w") as f:
        json.dump(out, f, indent=1)

    cols = DATASETS + ["mean6", "delta4", "mean4po", "mean5"]
    lines = [
        "Level-0 templates (template_seed unset), paired image-level bootstrap; full = rev_pooled_r1; "
        + "; ".join(f"{d}: n_images={m['n_images']} resamples={m['n_bootstrap']} seed={m['seed']}"
                    for d, m in meta.items()),
        "mean6 = 6-dataset mean; delta4 = mean over " + "/".join(PA_DATASETS)
        + "; mean4po = mean over " + "/".join(PO_DATASETS) + "; mean5 = mean over " + "/".join(NO_ITODD),
        "",
        "AP, 95% CI | " + " | ".join(cols),
    ]
    for v, row in ap_tab.items():
        lines.append(f"{v} | " + " | ".join(
            "-" if row.get(c) is None else fmt_ci(row[c]["ap"], row[c]["ci95"]) for c in cols))
    lines += ["", "Paired differences, AP points [95% CI] | " + " | ".join(cols)]
    for k, entry in diffs.items():
        lines.append(f"{k} | " + " | ".join(
            "-" if entry.get(c) is None else fmt_dci(entry[c]["diff"], entry[c]["ci95"]) for c in cols))
    lines += [""] + (checks or ["point APs match eval_bop_ap.py metric files where present"])
    with open(args.out + ".txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["seeds", "level0"], default="seeds")
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--paired", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.mode == "level0":
        level0(args)
        return

    # 1. point APs from eval_bop_ap.py
    ap_point = defaultdict(dict)  # (variant, dataset) -> {seed: ap}
    for path in glob.glob(osp.join(args.metrics, "rev2_*.json")):
        m = NAME.match(osp.basename(path))
        if not m or m["d"] not in DATASETS:
            continue
        with open(path) as f:
            ap_point[(m["v"], m["d"])][int(m["s"])] = 100.0 * json.load(f)["ap"]

    table = {}
    for v in VARIANTS:
        row = {}
        for d in DATASETS:
            vals = ap_point.get((v, d), {})
            if vals:
                x = np.array([vals[s] for s in sorted(vals)])
                row[d] = {
                    "seeds": sorted(vals),
                    "mean": float(x.mean()),
                    "std": float(x.std(ddof=1)) if len(x) > 1 else None,
                }
        seeds_all = sorted(
            set.intersection(*[set(ap_point.get((v, d), {})) for d in DATASETS])
        ) if all(ap_point.get((v, d)) for d in DATASETS) else []
        if seeds_all:
            per_seed = np.array([np.mean([ap_point[(v, d)][s] for d in DATASETS]) for s in seeds_all])
            row["mean"] = {
                "seeds": seeds_all,
                "mean": float(per_seed.mean()),
                "std": float(per_seed.std(ddof=1)) if len(per_seed) > 1 else None,
            }
        if row:
            table[v] = row

    # 2. paired differences
    reps = {}
    for d in DATASETS:
        path = osp.join(args.paired, f"{d}.json")
        if osp.exists(path):
            with open(path) as f:
                reps[d] = {k: 100.0 * np.asarray(r) for k, r in json.load(f)["replicates"].items()}
            with open(path) as f:
                pts = json.load(f)["variants"]
            reps[d]["_point"] = {k: 100.0 * v["ap"] for k, v in pts.items()}

    diffs = {}
    for a, b in PAIRS:
        entry = {}
        seeds_by_d = {}
        for d in DATASETS:
            if d not in reps:
                continue
            seeds = [
                s for s in range(10)
                if f"{a}_s{s}" in reps[d] and f"{b}_s{s}" in reps[d]
            ]
            if not seeds:
                continue
            seeds_by_d[d] = seeds
            per_seed = {}
            for s in seeds:
                rd = reps[d][f"{a}_s{s}"] - reps[d][f"{b}_s{s}"]
                pd = reps[d]["_point"][f"{a}_s{s}"] - reps[d]["_point"][f"{b}_s{s}"]
                per_seed[s] = {"diff": float(pd), "ci95": ci(rd)}
            avg_r = np.mean([reps[d][f"{a}_s{s}"] - reps[d][f"{b}_s{s}"] for s in seeds], axis=0)
            avg_p = np.mean([reps[d]["_point"][f"{a}_s{s}"] - reps[d]["_point"][f"{b}_s{s}"] for s in seeds])
            entry[d] = {"per_seed": per_seed, "seed_avg": {"seeds": seeds, "diff": float(avg_p), "ci95": ci(avg_r)}}
        if len(seeds_by_d) == len(DATASETS):
            common = sorted(set.intersection(*[set(s) for s in seeds_by_d.values()]))
            if common:
                mean_r = np.mean(
                    [np.mean([reps[d][f"{a}_s{s}"] - reps[d][f"{b}_s{s}"] for s in common], axis=0) for d in DATASETS],
                    axis=0,
                )
                mean_p = np.mean(
                    [np.mean([reps[d]["_point"][f"{a}_s{s}"] - reps[d]["_point"][f"{b}_s{s}"] for s in common]) for d in DATASETS]
                )
                entry["mean"] = {"seeds": common, "diff": float(mean_p), "ci95": ci(mean_r)}
                for s in common:
                    r = np.mean([reps[d][f"{a}_s{s}"] - reps[d][f"{b}_s{s}"] for d in DATASETS], axis=0)
                    p = np.mean([reps[d]["_point"][f"{a}_s{s}"] - reps[d]["_point"][f"{b}_s{s}"] for d in DATASETS])
                    entry["mean"][f"s{s}"] = {"diff": float(p), "ci95": ci(r)}
        if entry:
            diffs.setdefault(f"{a} - {b}", {}).update(entry)

    out = {"ap": table, "paired_diff": diffs}
    os.makedirs(osp.dirname(args.out) or ".", exist_ok=True)
    with open(args.out + ".json", "w") as f:
        json.dump(out, f, indent=1)

    lines = ["AP (mean +- sample std over seeds; n = seeds)", "variant | " + " | ".join(DATASETS + ["mean"])]
    for v, row in table.items():
        cells = []
        for d in DATASETS + ["mean"]:
            c = row.get(d)
            if c is None:
                cells.append("-")
            elif c["std"] is None:
                cells.append(f"{c['mean']:.1f} (n=1)")
            else:
                cells.append(f"{c['mean']:.1f} +- {c['std']:.1f} (n={len(c['seeds'])})")
        lines.append(f"{v} | " + " | ".join(cells))
    lines += ["", "Paired differences, AP points, seed-averaged [95% CI]"]
    for k, entry in diffs.items():
        cells = []
        for d in DATASETS:
            e = entry.get(d)
            cells.append("-" if e is None else
                         f"{e['seed_avg']['diff']:+.2f} [{e['seed_avg']['ci95'][0]:+.2f}, {e['seed_avg']['ci95'][1]:+.2f}]")
        e = entry.get("mean")
        cells.append("-" if e is None else f"{e['diff']:+.2f} [{e['ci95'][0]:+.2f}, {e['ci95'][1]:+.2f}] seeds={e['seeds']}")
        lines.append(f"{k} | " + " | ".join(cells))
    with open(args.out + ".txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
