"""COCO-style segmentation AP for BOP, with an image bootstrap.

Matches the paper: visibility at least 10%, at most 100 predictions per image,
AP averaged over IoU 0.50:0.05:0.95, then over objects.
"""
import argparse
import json
import os
import os.path as osp
from collections import defaultdict

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils


IOU_THRS = np.linspace(0.5, 0.95, 10)


def load_predictions(path):
    with open(path) as f:
        preds = json.load(f)
    per_image = defaultdict(list)
    for det in preds:
        key = (int(det["scene_id"]), int(det["image_id"]))
        per_image[key].append(det)
    for key in per_image:
        per_image[key] = sorted(per_image[key], key=lambda d: -float(d["score"]))[:100]
    return per_image


def dataset_split(dataset):
    if dataset in ("hb", "tless"):
        return "test_primesense"
    return "test"


def load_ground_truth(dataset_dir, split, min_visib=0.1):
    split_dir = osp.join(dataset_dir, split)
    scenes = sorted(
        d for d in os.listdir(split_dir) if osp.isdir(osp.join(split_dir, d)) and d.isdigit()
    )
    gt = defaultdict(lambda: defaultdict(list))
    n_images = 0
    for scene in scenes:
        scene_dir = osp.join(split_dir, scene)
        scene_id = int(scene)
        with open(osp.join(scene_dir, "scene_gt.json")) as f:
            scene_gt = json.load(f)
        with open(osp.join(scene_dir, "scene_gt_info.json")) as f:
            scene_info = json.load(f)
        rgb_dir = osp.join(scene_dir, "rgb")
        if osp.isdir(rgb_dir):
            frames = sorted(os.listdir(rgb_dir))
        else:
            frames = sorted(os.listdir(osp.join(scene_dir, "gray")))
        for frame_name in frames:
            frame_id = int(osp.splitext(frame_name)[0])
            # Frames absent from scene_gt are not part of the annotated split.
            if str(frame_id) not in scene_gt:
                continue
            n_images += 1
            key = (scene_id, frame_id)
            anns = scene_gt.get(str(frame_id), [])
            infos = scene_info.get(str(frame_id), [])
            for idx, (ann, info) in enumerate(zip(anns, infos)):
                if float(info["visib_fract"]) < min_visib:
                    continue
                mask_path = osp.join(
                    scene_dir, "mask_visib", f"{frame_id:06d}_{idx:06d}.png"
                )
                if not osp.exists(mask_path):
                    continue
                mask = np.array(Image.open(mask_path))
                if mask.ndim == 3:
                    mask = mask[:, :, 0]
                binary = np.asfortranarray((mask > 0).astype(np.uint8))
                rle = mask_utils.encode(binary)
                gt[key][int(ann["obj_id"])].append(rle)
    return gt, n_images


def greedy_flags(dets, gts):
    n_thr = len(IOU_THRS)
    if len(dets) == 0:
        return []
    scores = [float(d["score"]) for d in dets]
    if len(gts) == 0:
        return [(score, np.zeros(n_thr, dtype=bool)) for score in scores]
    dt_rles = []
    for det in dets:
        rle = det["segmentation"]
        if isinstance(rle["counts"], str):
            rle = {"size": rle["size"], "counts": rle["counts"].encode("utf-8")}
        dt_rles.append(rle)
    ious = np.array(mask_utils.iou(dt_rles, gts, [0] * len(gts)))
    if ious.ndim == 1:
        ious = ious.reshape(len(dets), -1)
    order = np.argsort(-np.asarray(scores))
    is_tp = np.zeros((len(dets), n_thr), dtype=bool)
    for t_i, thr in enumerate(IOU_THRS):
        matched = set()
        for di in order:
            best_iou = -1.0
            best_gi = None
            for gi in range(ious.shape[1]):
                if gi in matched:
                    continue
                if ious[di, gi] > best_iou:
                    best_iou = float(ious[di, gi])
                    best_gi = gi
            if best_gi is not None and best_iou >= thr:
                is_tp[di, t_i] = True
                matched.add(best_gi)
    return [(scores[i], is_tp[i]) for i in range(len(dets))]


def average_precision(scores_and_flags, n_pos, thr_index):
    if n_pos <= 0:
        return None
    if len(scores_and_flags) == 0:
        return 0.0
    order = np.argsort([-s for s, _ in scores_and_flags])
    tp = np.array([scores_and_flags[i][1][thr_index] for i in order], dtype=np.float64)
    fp = 1.0 - tp
    tp_c = np.cumsum(tp)
    fp_c = np.cumsum(fp)
    recall = tp_c / n_pos
    precision = tp_c / np.maximum(tp_c + fp_c, 1e-12)
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    points = np.linspace(0.0, 1.0, 101)
    ap = 0.0
    for t in points:
        hits = mpre[mrec >= t]
        ap += hits.max() if hits.size else 0.0
    return ap / 101.0


def dataset_ap(per_image_records, npos_per_obj):
    obj_aps = []
    for obj_id, n_pos in npos_per_obj.items():
        records = []
        for image_records in per_image_records:
            records.extend(image_records.get(obj_id, []))
        thr_aps = [
            average_precision(records, n_pos, t_i) for t_i in range(len(IOU_THRS))
        ]
        thr_aps = [a for a in thr_aps if a is not None]
        if thr_aps:
            obj_aps.append(float(np.mean(thr_aps)))
    if not obj_aps:
        return 0.0
    return float(np.mean(obj_aps))


def evaluate(pred_path, dataset_dir, dataset, n_bootstrap=1000, seed=0):
    preds = load_predictions(pred_path)
    gt, n_listed = load_ground_truth(dataset_dir, dataset_split(dataset))
    image_ids = sorted(set(gt.keys()) | set(preds.keys()))
    # Precompute per-image match flags and positive counts.
    per_image = {}
    npos = defaultdict(int)
    runtimes = []
    for image_id in image_ids:
        obj_records = {}
        gt_objs = gt.get(image_id, {})
        pred_objs = defaultdict(list)
        for det in preds.get(image_id, []):
            pred_objs[int(det["category_id"])].append(det)
            runtimes.append(float(det["time"]))
        obj_ids = set(gt_objs) | set(pred_objs)
        for obj_id in obj_ids:
            gts = gt_objs.get(obj_id, [])
            npos[obj_id] += len(gts)
            obj_records[obj_id] = greedy_flags(pred_objs.get(obj_id, []), gts)
        per_image[image_id] = obj_records

    image_list = list(per_image.keys())
    point = dataset_ap(per_image.values(), npos)
    rng = np.random.default_rng(seed)
    boots = []
    n = len(image_list)
    for _ in range(n_bootstrap):
        chosen = rng.choice(n, size=n, replace=True)
        records = []
        boot_npos = defaultdict(int)
        for idx in chosen:
            image_id = image_list[idx]
            records.append(per_image[image_id])
            for obj_id, gts in gt.get(image_id, {}).items():
                boot_npos[obj_id] += len(gts)
        boots.append(dataset_ap(records, boot_npos if boot_npos else npos))
    boots = np.array(boots)
    # Runtime is stored once per detection; reduce to one value per image.
    image_times = []
    for image_id, dets in preds.items():
        if dets:
            image_times.append(float(dets[0]["time"]))
    return {
        "dataset": dataset,
        "ap": point,
        "ap_ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
        "n_images": len(image_list),
        "n_images_with_gt_files": n_listed,
        "mean_time_s": float(np.mean(image_times)) if image_times else None,
        "n_bootstrap": n_bootstrap,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--root", required=True, help="Directory that contains the dataset folder")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    result = evaluate(
        args.pred,
        osp.join(args.root, args.dataset),
        args.dataset,
        n_bootstrap=args.bootstrap,
    )
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        os.makedirs(osp.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
