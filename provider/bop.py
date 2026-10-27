import logging, os
import os.path as osp
from tqdm import tqdm
import time
import numpy as np
import torchvision.transforms as T
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
import os.path as osp
from utils.poses.pose_utils import load_index_level_in_level2
import torch
from utils.bbox_utils import CropResizePad
import pytorch_lightning as pl
from provider.base_bop import BaseBOP
import imageio.v2 as imageio
from utils.inout import load_json

# Global RNG seed (numpy/torch/random). It does not select template views; the
# view subset is controlled by BOPTemplate(view_seed=...). Default unchanged.
GLOBAL_SEED = int(os.environ.get("PRISMA_GLOBAL_SEED", "2025"))
pl.seed_everything(GLOBAL_SEED)


class BOPTemplate(Dataset):
    def __init__(
        self,
        template_dir,
        obj_ids,
        processing_config,
        level_templates,
        pose_distribution,
        view_seed=None,
        view_level=1,
        num_views=42,
        **kwargs,
    ):
        """view_seed=None keeps the original behaviour: all views of
        level_templates (level 0 = 42 views), caches in template_dir.
        view_seed=k draws num_views of the views of icosphere level view_level
        (level 1 = 162 views) with np.random.RandomState(k); descriptor caches
        then go to a seed-specific sub-directory (self.cache_dir) so that runs
        with different subsets never share cached features."""
        self.template_dir = template_dir
        self.view_seed = view_seed
        self.cache_dir = template_dir
        if obj_ids is None:
            obj_ids = [
                int(obj_id[4:])
                for obj_id in os.listdir(template_dir)
                if obj_id.startswith("obj_") and osp.isdir(osp.join(template_dir, obj_id))
            ]
            obj_ids = sorted(obj_ids)
            logging.info(f"Found {obj_ids} objects in {self.template_dir}")
        self.obj_ids = obj_ids
        self.processing_config = processing_config
        self.rgb_transform = T.Compose(
            [
                T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
        self.proposal_processor = CropResizePad(self.processing_config.image_size)
        self.load_template_poses(level_templates, pose_distribution)
        if view_seed is not None:
            self.select_view_subset(int(view_seed), int(view_level), int(num_views), pose_distribution)

    def select_view_subset(self, seed, level, num_views, pose_distribution):
        candidates = load_index_level_in_level2(level, pose_distribution)
        if num_views > len(candidates):
            raise ValueError(f"num_views={num_views} > {len(candidates)} views at level {level}")
        rng = np.random.RandomState(seed)
        chosen = np.sort(rng.choice(len(candidates), size=num_views, replace=False))
        self.index_templates = candidates[chosen]
        self.cache_dir = osp.join(
            self.template_dir, f"views_level{level}_n{num_views}_seed{seed}"
        )
        os.makedirs(self.cache_dir, exist_ok=True)
        missing = [
            f"obj_{obj_id:06d}/{int(i):06d}.png"
            for obj_id in self.obj_ids
            for i in self.index_templates
            if not osp.exists(f"{self.template_dir}/obj_{obj_id:06d}/{int(i):06d}.png")
        ]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} level-{level} templates missing in {self.template_dir} "
                f"(e.g. {missing[0]}); run lab/render_templates_level.py first."
            )
        np.save(osp.join(self.cache_dir, "view_index_level2.npy"), self.index_templates)
        logging.info(
            f"Template views: seed {seed}, {num_views} of {len(candidates)} level-{level} views, "
            f"cache {self.cache_dir}"
        )

    def __len__(self):
        return len(self.obj_ids)

    def load_template_poses(self, level_templates, pose_distribution):
        if pose_distribution == "all":
            self.index_templates = load_index_level_in_level2(level_templates, "all")
        else:
            raise NotImplementedError

    def __getitem__(self, idx):
        templates, masks, boxes = [], [], []
        for id_template in self.index_templates:
            image = Image.open(
                f"{self.template_dir}/obj_{self.obj_ids[idx]:06d}/{id_template:06d}.png"
            )
            boxes.append(image.getbbox())

            mask = image.getchannel("A")
            mask = torch.from_numpy(np.array(mask) / 255).float()
            masks.append(mask.unsqueeze(-1))

            image = torch.from_numpy(np.array(image.convert("RGB")) / 255).float()
            templates.append(image)

        templates = torch.stack(templates).permute(0, 3, 1, 2)
        masks = torch.stack(masks).permute(0, 3, 1, 2)
        boxes = torch.tensor(np.array(boxes))
        templates_croped = self.proposal_processor(images=templates, boxes=boxes)
        masks_cropped = self.proposal_processor(images=masks, boxes=boxes)
        return {
            "templates": self.rgb_transform(templates_croped),
            "template_masks": masks_cropped[:, 0, :, :],
        }


class BaseBOPTest(BaseBOP):
    def __init__(
        self,
        root_dir,
        split,
        **kwargs,
    ):
        self.root_dir = root_dir
        self.split = split
        self.load_list_scene(split=split)
        self.load_metaData(reset_metaData=True)
        # shuffle metadata
        self.metaData = self.metaData.sample(frac=1, random_state=2021).reset_index()
        self.camemra_params = {}
        for scenes in self.list_scenes:
            scenes_id = scenes.split("/")[-1]
            self.camemra_params.setdefault(scenes_id, load_json(osp.join(scenes, "scene_camera.json")))
        self.load_test_targets()
        self.rgb_transform = T.Compose(
            [
                T.ToTensor(),
                T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )

    def load_test_targets(self):
        """Per-image target object ids from test_targets_bop19.json (used only by
        the present/absent prompt controls; empty if the file is not found)."""
        self.test_targets = {}
        name = osp.basename(osp.normpath(self.root_dir))
        for path in (
            osp.join(self.root_dir, name, "test_targets_bop19.json"),
            osp.join(self.root_dir, "test_targets_bop19.json"),
        ):
            if osp.exists(path):
                for target in load_json(path):
                    key = (int(target["scene_id"]), int(target["im_id"]))
                    self.test_targets.setdefault(key, set()).add(int(target["obj_id"]))
                logging.info(f"Loaded test targets for {len(self.test_targets)} images from {path}")
                break

    def load_depth_img(self, idx):
        depth_path = self.metaData.iloc[idx]["depth_path"]
        if depth_path is None:
            if self.root_dir.split("/")[-1] == "itodd":
                depth_path = self.metaData.iloc[idx]["rgb_path"].replace("gray", "depth")
            else:
                depth_path = self.metaData.iloc[idx]["rgb_path"].replace("rgb", "depth")
        depth = np.array(imageio.imread(depth_path))
        return depth

    def __getitem__(self, idx):
        rgb_path = self.metaData.iloc[idx]["rgb_path"]
        scene_id = self.metaData.iloc[idx]["scene_id"]
        frame_id = self.metaData.iloc[idx]["frame_id"]
        cam_intrinsic = self.metaData.iloc[idx]["intrinsic"]
        image = Image.open(rgb_path)
        image_tensor = self.rgb_transform(image.convert("RGB"))
        depth = self.load_depth_img(idx)
        cam_intrinsic = np.array(cam_intrinsic).reshape((3, 3))
        depth_scale = self.camemra_params[scene_id][f"{frame_id}"]["depth_scale"]
        
        sceen_path = os.path.dirname(os.path.dirname(rgb_path))

        return dict(
            image=image_tensor,
            rgb_path = rgb_path,
            scene_id=scene_id,
            frame_id=frame_id,
            depth=depth.astype(np.int32),
            cam_intrinsic=cam_intrinsic,
            depth_scale=depth_scale,
            scene_path=sceen_path,
            target_obj_ids=torch.as_tensor(
                sorted(self.test_targets.get((int(scene_id), int(frame_id)), ())),
                dtype=torch.long,
            ),
        )

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from omegaconf import DictConfig, OmegaConf
    from torchvision.utils import make_grid, save_image

    processing_config = OmegaConf.create(
        {
            "image_size": 224,
        }
    )
    inv_rgb_transform = T.Compose(
        [
            T.Normalize(
                mean=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
                std=[1 / 0.229, 1 / 0.224, 1 / 0.225],
            ),
        ]
    )
    dataset = BOPTemplate(
        template_dir="/home/nguyen/Documents/datasets/bop23/datasets/templates_pyrender/lmo",
        obj_ids=None,
        level_templates=0,
        pose_distribution="all",
        processing_config=processing_config,
    )
    for idx in tqdm(range(len(dataset))):
        sample = dataset[idx]
        sample["templates"] = inv_rgb_transform(sample["templates"])
        save_image(sample["templates"], f"./tmp/lm_{idx}.png", nrow=7)