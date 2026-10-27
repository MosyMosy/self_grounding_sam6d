"""Fill scene_gt.json for BOP test sets that publish masks but not poses.

HB and ITODD ship mask_visib without scene_gt. Object ids are recovered by
matching each visible mask to the CAD templates of the objects listed for that
image. Poses are left as identity; only obj_id and visib_fract are used by
lab/eval_bop_ap.py.
"""
import argparse
import json
import os
import os.path as osp
import sys
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

sys.path.append(osp.dirname(osp.dirname(osp.abspath(__file__))))

from model.dinov2 import _make_dinov2_model

ROOT = os.environ.get("PRISMA_BOP_ROOT", "./data/prisma_bop") + "/BOP"
CKPT = "checkpoints/dinov2/dinov2_vitb14_pretrain.pth"
HB_SCENE_OBJECTS = {
    3: [4, 9, 19, 29],
    5: [3, 12, 15, 22, 23],
    13: [1, 4, 8, 10, 17, 18, 32, 33],
}


def load_encoder():
    torch.set_num_threads(8)
    model = _make_dinov2_model(
        arch_name="vit_base",
        img_size=518,
        patch_size=14,
        block_chunks=0,
        num_register_tokens=0,
        pretrained=False,
    )
    state = torch.load(CKPT, map_location="cpu")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


NORM = T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))


def encode(model, images):
    """images: uint8 NHWC RGB -> (N, D) CLS."""
    batch = torch.from_numpy(images).float().permute(0, 3, 1, 2) / 255.0
    batch = NORM(batch)
    with torch.no_grad():
        out = model.forward_features(batch)
    feat = out["x_norm_clstoken"]
    return F.normalize(feat, dim=-1).numpy()


def resize_rgb(arr, size=224):
    im = Image.fromarray(arr)
    im = im.resize((size, size), Image.BILINEAR)
    return np.asarray(im)


def masked_crop(rgb, mask, size=224):
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return resize_rgb(np.zeros((size, size, 3), np.uint8), size)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = rgb[y0:y1, x0:x1].copy()
    m = mask[y0:y1, x0:x1] > 0
    if crop.ndim == 2:
        crop = np.repeat(crop[:, :, None], 3, axis=2)
    crop[~m] = 0
    return resize_rgb(crop, size)


def template_bank(model, dataset, obj_ids, cache_path):
    if osp.exists(cache_path):
        saved = torch.load(cache_path, map_location="cpu")
        return {int(k): v for k, v in saved.items()}
    bank = {}
    tmpl_root = osp.join(ROOT, "templates_pyrender", dataset)
    for obj_id in obj_ids:
        folder = osp.join(tmpl_root, f"obj_{obj_id:06d}")
        paths = sorted(p for p in os.listdir(folder) if p.endswith(".png"))
        crops = []
        for name in paths:
            im = Image.open(osp.join(folder, name)).convert("RGBA")
            arr = np.array(im)
            crops.append(masked_crop(arr[:, :, :3], arr[:, :, 3]))
        feats = []
        for start in range(0, len(crops), 16):
            feats.append(encode(model, np.stack(crops[start : start + 16])))
        bank[obj_id] = np.concatenate(feats, axis=0)
        print(f"templates {dataset} obj {obj_id}: {bank[obj_id].shape[0]}", flush=True)
    torch.save({k: v for k, v in bank.items()}, cache_path)
    return bank


def assign_one(feat, bank, candidates):
    best_id, best_s = None, -1.0
    for obj_id in candidates:
        score = float(np.max(bank[obj_id] @ feat))
        if score > best_s:
            best_id, best_s = obj_id, score
    return best_id, best_s


def load_rgb(path):
    im = Image.open(path)
    arr = np.array(im)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    return arr[:, :, :3]


def scene_frames(scene_dir):
    mask_dir = osp.join(scene_dir, "mask_visib")
    per = defaultdict(list)
    for name in os.listdir(mask_dir):
        im_s, gt_s = name[:-4].split("_")
        per[int(im_s)].append(int(gt_s))
    return per


def visib_and_crop(scene_dir, rgb, im_id, gt_id):
    full = np.array(Image.open(osp.join(scene_dir, "mask", f"{im_id:06d}_{gt_id:06d}.png")))
    vis = np.array(Image.open(osp.join(scene_dir, "mask_visib", f"{im_id:06d}_{gt_id:06d}.png")))
    if full.ndim == 3:
        full = full[:, :, 0]
    if vis.ndim == 3:
        vis = vis[:, :, 0]
    fa = int((full > 0).sum())
    va = int((vis > 0).sum())
    fract = (va / fa) if fa else 0.0
    crop = masked_crop(rgb, vis if va else full)
    return fract, crop


def validate_split(model, dataset, split_name, obj_ids, max_images):
    bank = template_bank(
        model,
        dataset,
        obj_ids,
        f"/tmp/tmpl_bank_{dataset}_vitb.pt",
    )
    split = osp.join(ROOT, dataset, split_name)
    scenes = sorted(d for d in os.listdir(split) if d.isdigit())
    correct = total = 0
    used = 0
    for scene in scenes:
        scene_dir = osp.join(split, scene)
        gt = json.load(open(osp.join(scene_dir, "scene_gt.json")))
        frames = scene_frames(scene_dir)
        rgb_dir = osp.join(scene_dir, "rgb")
        for im_id in sorted(frames):
            if used >= max_images:
                break
            anns = gt[str(im_id)]
            gts = sorted(frames[im_id])
            if gts != list(range(len(anns))):
                continue
            candidates = sorted({int(a["obj_id"]) for a in anns})
            rgb = load_rgb(osp.join(rgb_dir, f"{im_id:06d}.png"))
            crops = []
            truth = []
            for gt_id, ann in enumerate(anns):
                _, crop = visib_and_crop(scene_dir, rgb, im_id, gt_id)
                crops.append(crop)
                truth.append(int(ann["obj_id"]))
            feats = encode(model, np.stack(crops))
            for feat, obj_id in zip(feats, truth):
                pred, _ = assign_one(feat, bank, candidates)
                correct += int(pred == obj_id)
                total += 1
            used += 1
        if used >= max_images:
            break
    print(f"{dataset} within-image candidates: {correct}/{total} = {correct/max(total,1):.3f}")


def write_dataset(model, dataset):
    if dataset == "hb":
        split = osp.join(ROOT, "hb/test_primesense")
        scenes = ["000003", "000005", "000013"]
        obj_ids = sorted({i for ids in HB_SCENE_OBJECTS.values() for i in ids})
        targets = None
    elif dataset == "itodd":
        split = osp.join(ROOT, "itodd/test")
        scenes = ["000001"]
        targets = json.load(open(osp.join(ROOT, "itodd/itodd/test_targets_bop19.json")))
        by = defaultdict(list)
        for t in targets:
            by[int(t["im_id"])].append(t)
        obj_ids = sorted({int(t["obj_id"]) for t in targets})
    else:
        raise ValueError(dataset)
    bank = template_bank(
        model, dataset, obj_ids, f"/tmp/tmpl_bank_{dataset}_vitb.pt"
    )
    for scene in scenes:
        scene_dir = osp.join(split, scene)
        gt_path = osp.join(scene_dir, "scene_gt.json")
        if osp.exists(gt_path):
            print("exists", gt_path)
            continue
        frames = scene_frames(scene_dir)
        color_dir = osp.join(scene_dir, "rgb")
        if not osp.isdir(color_dir):
            color_dir = osp.join(scene_dir, "gray")
        scene_gt = {}
        scene_info = {}
        n_cls = 0
        for im_id in sorted(frames):
            gts = sorted(frames[im_id])
            if gts != list(range(len(gts))):
                raise RuntimeError(f"noncontiguous mask ids {scene} {im_id} {gts}")
            rgb = load_rgb(osp.join(color_dir, f"{im_id:06d}.png"))
            if dataset == "hb":
                candidates = HB_SCENE_OBJECTS[int(scene)]
            else:
                ts = by[im_id]
                candidates = sorted({int(t["obj_id"]) for t in ts})
            crops = []
            fracts = []
            for gt_id in gts:
                fract, crop = visib_and_crop(scene_dir, rgb, im_id, gt_id)
                fracts.append(fract)
                crops.append(crop)
            if len(candidates) == 1:
                preds = candidates * len(gts)
            else:
                feats = encode(model, np.stack(crops))
                preds = [assign_one(feat, bank, candidates)[0] for feat in feats]
                n_cls += len(preds)
            scene_gt[str(im_id)] = [
                {
                    "cam_R_m2c": [1, 0, 0, 0, 1, 0, 0, 0, 1],
                    "cam_t_m2c": [0, 0, 0],
                    "obj_id": int(obj_id),
                }
                for obj_id in preds
            ]
            scene_info[str(im_id)] = [
                {"visib_fract": float(fract)} for fract in fracts
            ]
        with open(gt_path, "w") as f:
            json.dump(scene_gt, f)
        with open(osp.join(scene_dir, "scene_gt_info.json"), "w") as f:
            json.dump(scene_info, f)
        print(f"wrote {scene} images={len(scene_gt)} classified_masks={n_cls}")


def write_itodd_single_object():
    """Label ITODD masks when the image contains one object id."""
    split = osp.join(ROOT, "itodd/test/000001")
    gt_path = osp.join(split, "scene_gt.json")
    if osp.exists(gt_path):
        print("exists", gt_path)
        return
    targets = json.load(open(osp.join(ROOT, "itodd/itodd/test_targets_bop19.json")))
    by = defaultdict(list)
    for t in targets:
        by[int(t["im_id"])].append(t)
    frames = scene_frames(split)
    scene_gt, scene_info = {}, {}
    skipped = []
    for im_id, gts in sorted(frames.items()):
        gts = sorted(gts)
        ts = by[im_id]
        n_tgt = sum(int(t["inst_count"]) for t in ts)
        ids = {int(t["obj_id"]) for t in ts}
        if len(ids) != 1 or n_tgt != len(gts) or gts != list(range(len(gts))):
            skipped.append(im_id)
            continue
        obj_id = next(iter(ids))
        anns = []
        infos = []
        for gt_id in gts:
            full = np.array(Image.open(osp.join(split, "mask", f"{im_id:06d}_{gt_id:06d}.png")))
            vis = np.array(Image.open(osp.join(split, "mask_visib", f"{im_id:06d}_{gt_id:06d}.png")))
            if full.ndim == 3:
                full = full[:, :, 0]
            if vis.ndim == 3:
                vis = vis[:, :, 0]
            fa = int((full > 0).sum())
            va = int((vis > 0).sum())
            anns.append(
                {
                    "cam_R_m2c": [1, 0, 0, 0, 1, 0, 0, 0, 1],
                    "cam_t_m2c": [0, 0, 0],
                    "obj_id": int(obj_id),
                }
            )
            infos.append({"visib_fract": float(va / fa) if fa else 0.0})
        scene_gt[str(im_id)] = anns
        scene_info[str(im_id)] = infos
    with open(gt_path, "w") as f:
        json.dump(scene_gt, f)
    with open(osp.join(split, "scene_gt_info.json"), "w") as f:
        json.dump(scene_info, f)
    print(f"itodd labeled images={len(scene_gt)} skipped={skipped}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=["validate", "validate_ycbv", "validate_lmo", "hb", "itodd", "itodd_single"],
    )
    parser.add_argument("--max-images", type=int, default=30)
    args = parser.parse_args()
    if args.mode == "itodd_single":
        write_itodd_single_object()
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    model = load_encoder()
    if args.mode == "validate":
        validate_split(model, "tless", "test_primesense", list(range(1, 31)), args.max_images)
    elif args.mode == "validate_ycbv":
        validate_split(model, "ycbv", "test", list(range(1, 22)), args.max_images)
    elif args.mode == "validate_lmo":
        validate_split(model, "lmo", "test", [1, 5, 6, 8, 9, 10, 11, 12], args.max_images)
    else:
        write_dataset(model, args.mode)


if __name__ == "__main__":
    main()
