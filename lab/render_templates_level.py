"""Render the Pyrender templates of one icosphere level (default: level 1, 162 views).

Same renderer, intrinsics, lighting and unit handling as lab/render_level0_templates.py.
Files are named by level-2 pose index, so level-0 and level-1 views share one folder.
Only views whose PNG is missing are rendered; existing files (the 42 level-0 views,
which are a subset of level 1) are left untouched.

Usage: python lab/render_templates_level.py ROOT LEVEL DATASET [DATASET ...]
       python lab/render_templates_level.py --check ROOT DATASET   (re-render the
       level-0 views of the first object to a temp dir and compare with the files on disk)
"""
import os
import os.path as osp
import sys
import tempfile

import numpy as np
import trimesh

sys.path.append(osp.dirname(osp.dirname(osp.abspath(__file__))))

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

from provider.base_bop import OBJ_IDS  # noqa: E402
from utils.poses.pyrender import render  # noqa: E402
from utils.trimesh_utils import as_mesh, get_obj_diameter  # noqa: E402

POSE_DIR = osp.join(osp.dirname(osp.dirname(osp.abspath(__file__))), "utils/poses/predefined_poses")


def setup(dataset, model_dir, obj_id):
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
    cad_path = osp.join(model_dir, f"obj_{obj_id:06d}.ply")
    diameter = get_obj_diameter(cad_path)
    mesh = as_mesh(trimesh.load(cad_path))
    if diameter > 10:
        mesh.apply_scale(0.001)
    import pyrender

    if dataset == "tless":
        color = 0.4
        mesh.visual.face_colors = np.ones((len(mesh.faces), 3)) * color
        mesh.visual.vertex_colors = np.ones((len(mesh.vertices), 3)) * color
        mesh = pyrender.Mesh.from_trimesh(mesh, smooth=False)
    else:
        mesh = pyrender.Mesh.from_trimesh(as_mesh(mesh))
    return mesh, intrinsic, img_size


def render_indices(mesh, intrinsic, img_size, level2, indices, out_dir):
    poses = level2[indices].copy()
    poses[:, :3, 3] = poses[:, :3, 3] / 1000.0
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
        os.replace(osp.join(tmp_dir, f"{seq_i:06d}.png"), osp.join(out_dir, f"{int(pose_i):06d}.png"))
    os.rmdir(tmp_dir)


def main():
    level2 = np.load(osp.join(POSE_DIR, "obj_poses_level2.npy"))
    if sys.argv[1] == "--check":
        from PIL import Image

        root, dataset = sys.argv[2], sys.argv[3]
        obj_id = OBJ_IDS[dataset][0]
        indices = np.load(osp.join(POSE_DIR, "idx_all_level0_in_level2.npy"))
        mesh, intrinsic, img_size = setup(dataset, osp.join(root, "BOP", dataset, "models"), obj_id)
        ref_dir = osp.join(root, "BOP", "templates_pyrender", dataset, f"obj_{obj_id:06d}")
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = osp.join(tmp, "out")
            os.makedirs(out_dir)
            render_indices(mesh, intrinsic, img_size, level2, indices, out_dir)
            diffs = []
            for i in indices:
                a = np.asarray(Image.open(osp.join(out_dir, f"{int(i):06d}.png")), dtype=np.int16)
                b = np.asarray(Image.open(osp.join(ref_dir, f"{int(i):06d}.png")), dtype=np.int16)
                diffs.append(int(np.abs(a - b).max()))
        print(f"check {dataset} obj {obj_id}: max abs pixel diff over {len(indices)} views = {max(diffs)}")
        return

    root, level, datasets = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    indices = np.load(osp.join(POSE_DIR, f"idx_all_level{level}_in_level2.npy"))
    for dataset in datasets:
        model_dir = osp.join(root, "BOP", dataset, "models")
        out_root = osp.join(root, "BOP", "templates_pyrender", dataset)
        for obj_id in OBJ_IDS[dataset]:
            out_dir = osp.join(out_root, f"obj_{obj_id:06d}")
            os.makedirs(out_dir, exist_ok=True)
            missing = np.array(
                [i for i in indices if not osp.exists(osp.join(out_dir, f"{int(i):06d}.png"))],
                dtype=np.int64,
            )
            if len(missing) == 0:
                print(f"skip {dataset} obj {obj_id} (level {level} complete)")
                continue
            mesh, intrinsic, img_size = setup(dataset, model_dir, obj_id)
            render_indices(mesh, intrinsic, img_size, level2, missing, out_dir)
            print(f"rendered {dataset} obj {obj_id}: {len(missing)} level-{level} views")


if __name__ == "__main__":
    main()
