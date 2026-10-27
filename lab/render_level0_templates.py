"""Render the 42 level-0 viewpoints used by PRISMA.

Filenames are the level-2 pose indices, which is what BOPTemplate loads.
"""
import os
import os.path as osp
import sys

import numpy as np
import trimesh

sys.path.append(osp.dirname(osp.dirname(osp.abspath(__file__))))

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

from provider.base_bop import OBJ_IDS
from utils.poses.pyrender import render
from utils.trimesh_utils import as_mesh, get_obj_diameter


def main():
    root = sys.argv[1]
    datasets = sys.argv[2:]
    pose_dir = osp.join(
        osp.dirname(osp.dirname(osp.abspath(__file__))),
        "utils/poses/predefined_poses",
    )
    level2 = np.load(osp.join(pose_dir, "obj_poses_level2.npy"))
    indices = np.load(osp.join(pose_dir, "idx_all_level0_in_level2.npy"))
    poses = level2[indices].copy()
    poses[:, :3, 3] = poses[:, :3, 3] / 1000.0

    for dataset in datasets:
        dataset_dir = osp.join(root, "BOP", dataset)
        model_dir = osp.join(dataset_dir, "models")
        out_root = osp.join(root, "BOP", "templates_pyrender", dataset)
        os.makedirs(out_root, exist_ok=True)
        if dataset == "tless":
            intrinsic = np.asarray(
                [1075.65091572, 0.0, 360, 0.0, 1073.90347929, 270, 0.0, 0.0, 1.0]
            ).reshape(3, 3)
            img_size = (540, 720)
        else:
            intrinsic = np.array(
                [[572.4114, 0.0, 325.2611], [0.0, 573.57043, 242.04899], [0.0, 0.0, 1.0]]
            )
            img_size = (480, 640)

        for obj_id in OBJ_IDS[dataset]:
            out_dir = osp.join(out_root, f"obj_{obj_id:06d}")
            expected = osp.join(out_dir, f"{int(indices[-1]):06d}.png")
            if osp.exists(expected):
                print(f"skip {dataset} obj {obj_id}")
                continue
            cad_path = osp.join(model_dir, f"obj_{obj_id:06d}.ply")
            diameter = get_obj_diameter(cad_path)
            mesh = as_mesh(trimesh.load(cad_path))
            # BOP CAD is in millimeters. The old cutoff (diameter > 100)
            # left ITODD obj 28 (68 mm) in millimeter units while the camera
            # sits one meter away, so many views rendered empty.
            if diameter > 10:
                mesh.apply_scale(0.001)
            if dataset == "tless":
                color = 0.4
                mesh.visual.face_colors = np.ones((len(mesh.faces), 3)) * color
                mesh.visual.vertex_colors = np.ones((len(mesh.vertices), 3)) * color
                mesh = __import__("pyrender").Mesh.from_trimesh(mesh, smooth=False)
            else:
                mesh = __import__("pyrender").Mesh.from_trimesh(as_mesh(mesh))
            os.makedirs(out_dir, exist_ok=True)
            # render() names files 0..N-1. Write to a temp dir then rename to level-2 ids.
            tmp_dir = out_dir + "_seq"
            os.makedirs(tmp_dir, exist_ok=True)
            render(
                output_dir=tmp_dir,
                mesh=mesh,
                obj_poses=poses,
                intrinsic=intrinsic,
                img_size=img_size,
                light_itensity=0.6,
            )
            for seq_i, pose_i in enumerate(indices):
                src = osp.join(tmp_dir, f"{seq_i:06d}.png")
                dst = osp.join(out_dir, f"{int(pose_i):06d}.png")
                os.replace(src, dst)
            os.rmdir(tmp_dir)
            print(f"rendered {dataset} obj {obj_id}")


if __name__ == "__main__":
    main()
