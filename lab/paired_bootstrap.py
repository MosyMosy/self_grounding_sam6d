"""Paired image-level bootstrap of segmentation AP for several prediction files.

Uses the matching and AP definition of lab/eval_bop_ap.py (visibility >= 0.1,
<= 100 detections per image, IoU 0.50:0.05:0.95, 101-point interpolation,
mean over objects). Every variant is scored on the SAME resampled image
multiset in each replicate, so differences between variants get a paired CI.

Resampling with replacement is implemented as integer image weights: a
detection's contribution to the cumulative TP/FP counts is multiplied by the
number of times its image was drawn. This is equivalent to duplicating the
image (duplicated detections share score and match flags, so the interpolated
precision envelope is unchanged).

Output: one JSON per dataset with point AP, 95% percentile CI per variant,
paired-difference CIs, and the per-replicate AP matrix (for pooling across
datasets).
"""
import argparse
import json
import os
import os.path as osp
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from eval_bop_ap import (  # noqa: E402
    IOU_THRS,
    dataset_split,
    greedy_flags,
    load_ground_truth,
    load_predictions,
)

POINTS = np.linspace(0.0, 1.0, 101)


def build_records(pred_path, gt, image_index, restrict_to_gt):
    """Return {obj_id: (scores[M], tp[M,10], img[M])} sorted by descending score."""
    preds = load_predictions(pred_path)
    per_obj = defaultdict(lambda: ([], [], []))
    for image_id, dets in preds.items():
        if restrict_to_gt and image_id not in gt:
            continue
        if image_id not in image_index:
            continue
        idx = image_index[image_id]
        by_obj = defaultdict(list)
        for det in dets:
            by_obj[int(det["category_id"])].append(det)
        gt_objs = gt.get(image_id, {})
        for obj_id, odets in by_obj.items():
            for score, flags in greedy_flags(odets, gt_objs.get(obj_id, [])):
                s, t, im = per_obj[obj_id]
                s.append(score)
                t.append(flags)
                im.append(idx)
    out = {}
    for obj_id, (s, t, im) in per_obj.items():
        s = np.asarray(s, dtype=np.float64)
        order = np.argsort(-s, kind="mergesort")
        out[obj_id] = (
            s[order],
            np.asarray(t, dtype=np.float64)[order],
            np.asarray(im, dtype=np.int64)[order],
        )
    return out


def weighted_ap(tp, img, weights, n_pos):
    """AP averaged over the 10 IoU thresholds for one object."""
    if n_pos <= 0:
        return None
    if tp.shape[0] == 0:
        return 0.0
    w = weights[img][:, None]
    tp_c = np.cumsum(tp * w, axis=0)
    fp_c = np.cumsum((1.0 - tp) * w, axis=0)
    recall = tp_c / n_pos
    precision = tp_c / np.maximum(tp_c + fp_c, 1e-12)
    n_thr = tp.shape[1]
    mrec = np.vstack([np.zeros((1, n_thr)), recall, np.ones((1, n_thr))])
    mpre = np.vstack([np.zeros((1, n_thr)), precision, np.zeros((1, n_thr))])
    mpre = np.maximum.accumulate(mpre[::-1], axis=0)[::-1]
    aps = []
    for t_i in range(n_thr):
        idx = np.searchsorted(mrec[:, t_i], POINTS, side="left")
        valid = idx < mrec.shape[0]
        vals = np.zeros_like(POINTS)
        vals[valid] = mpre[idx[valid], t_i]
        aps.append(vals.sum() / 101.0)
    return float(np.mean(aps))


def dataset_ap(records, npos_img, weights):
    """npos_img: {obj_id: array[n_images]} of GT counts per image."""
    obj_aps = []
    for obj_id, per_img in npos_img.items():
        n_pos = float(np.dot(per_img, weights))
        if n_pos <= 0:
            continue
        if obj_id in records:
            _, tp, img = records[obj_id]
        else:
            tp, img = np.zeros((0, len(IOU_THRS))), np.zeros(0, dtype=np.int64)
        obj_aps.append(weighted_ap(tp, img, weights, n_pos))
    return float(np.mean(obj_aps)) if obj_aps else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--variant", action="append", required=True, help="name=path")
    ap.add_argument("--pair", action="append", default=[], help="a-b (AP_a minus AP_b)")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--restrict-to-gt", action="store_true",
                    help="drop predictions on images that have no GT entry")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    variants = [v.split("=", 1) for v in args.variant]
    gt, n_listed = load_ground_truth(osp.join(args.root, args.dataset), dataset_split(args.dataset))
    image_ids = set(gt.keys())
    if not args.restrict_to_gt:
        for _, path in variants:
            image_ids |= set(load_predictions(path).keys())
    image_list = sorted(image_ids)
    image_index = {k: i for i, k in enumerate(image_list)}
    n = len(image_list)

    npos_img = defaultdict(lambda: np.zeros(n))
    for image_id, objs in gt.items():
        for obj_id, rles in objs.items():
            npos_img[obj_id][image_index[image_id]] += len(rles)
    npos_img = dict(npos_img)

    records = {}
    for name, path in variants:
        records[name] = build_records(path, gt, image_index, args.restrict_to_gt)
        print(f"{args.dataset} {name}: loaded", flush=True)

    ones = np.ones(n)
    point = {name: dataset_ap(records[name], npos_img, ones) for name, _ in variants}

    rng = np.random.default_rng(args.seed)
    boots = {name: [] for name, _ in variants}
    for b in range(args.bootstrap):
        chosen = rng.choice(n, size=n, replace=True)
        weights = np.bincount(chosen, minlength=n).astype(np.float64)
        for name, _ in variants:
            boots[name].append(dataset_ap(records[name], npos_img, weights))
    boots = {k: np.asarray(v) for k, v in boots.items()}

    def ci(x):
        return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]

    result = {
        "dataset": args.dataset,
        "n_images": n,
        "n_images_with_gt": len(gt),
        "n_images_listed": n_listed,
        "restrict_to_gt": bool(args.restrict_to_gt),
        "n_bootstrap": args.bootstrap,
        "seed": args.seed,
        "variants": {
            name: {"path": path, "ap": point[name], "ap_ci95": ci(boots[name])}
            for name, path in variants
        },
        "pairs": {},
        "replicates": {k: v.tolist() for k, v in boots.items()},
    }
    for pair in args.pair:
        a, b = pair.split("-", 1)
        d = boots[a] - boots[b]
        result["pairs"][f"{a} - {b}"] = {
            "diff": point[a] - point[b],
            "diff_ci95": ci(d),
            "frac_replicates_gt0": float(np.mean(d > 0)),
        }
    os.makedirs(osp.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f)
    for name, _ in variants:
        v = result["variants"][name]
        print(f"{args.dataset} {name}: AP {100*v['ap']:.2f} [{100*v['ap_ci95'][0]:.2f}, {100*v['ap_ci95'][1]:.2f}]")
    for k, v in result["pairs"].items():
        print(f"{args.dataset} {k}: {100*v['diff']:+.2f} [{100*v['diff_ci95'][0]:+.2f}, {100*v['diff_ci95'][1]:+.2f}]")


if __name__ == "__main__":
    main()
