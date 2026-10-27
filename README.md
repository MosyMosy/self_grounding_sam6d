# Prompt Generation for Model-Based Instance Segmentation of Unseen Objects


## Requirements
Create conda environment:

```
conda env create -f environment.yml
conda activate SG-SAM

pip install pip==23.3.2
pip install pytorch-lightning==1.8.1

# for using SAM
pip install git+https://github.com/facebookresearch/segment-anything.git


# for using fastSAM
pip install ultralytics==8.0.135
```


## Data Preparation

Please refer to [[link](https://github.com/JiehongLin/SAM-6D/tree/main/SAM-6D/Data)] for more details.


## Foundation Model Download

Download model weights of [Segmenting Anything](https://github.com/facebookresearch/segment-anything):
```
python download_sam.py
```

Download model weights of [Fast Segmenting Anything](https://github.com/CASIA-IVA-Lab/FastSAM):
```
python download_fastsam.py
```

Download model weights of ViT pre-trained by [DINOv2](https://github.com/facebookresearch/dinov2):
```
python download_dinov2.py
```


## Evaluation on BOP Datasets

To evaluate the model on BOP datasets, please run the following commands:

```
# Specify a specific GPU
export CUDA_VISIBLE_DEVICES=0

# For our MPG (all datasets):
for dataset in icbin ycbv tudl lmo tless itodd hb; do python run_inference.py model=ISM_sam_prompt prompt_mode=normal weight_scores=False name_exp=prompt dataset_name=$dataset; done

# For our MPG + SG (all datasets):
for dataset in icbin ycbv tudl lmo tless itodd hb; do python run_inference.py model=ISM_sam_prompt prompt_mode=self_grounding weight_scores=False name_exp=prompt dataset_name=$dataset; done

# For our MPG + SG + CW(all datasets):
for dataset in icbin ycbv tudl lmo tless itodd hb; do python run_inference.py model=ISM_sam_prompt prompt_mode=self_grounding weight_scores=True name_exp=prompt dataset_name=$dataset; done
```

To rebuild all the figures and analysis, use the scripts provided in the lab directory:

## Acknowledgments

This code is based on the [SAM6D](https://github.com/JiehongLin/SAM-6D) codebase. We appreciate all their efforts and thank them for sharing the code.

                                                              

## Revision experiments (Pattern Recognition, 2026)

Scripts for the controls, repeated runs and statistics reported in the revised paper are in `lab/`:

- `lab/run_revision2.sh [--dry-run] [first [last]]`: resumable experiment queue.
  - Step 1 runs level-0 SAM6D grid prompting, MPG and MPG+SG.
  - Step 2 runs the present/absent prototype control.
  - Step 3 reruns the per-object control.
  - Steps 4–5 run the seeded template subsets (42 of the 162 level-1 Pyrender views).
  - Step 6 exports HB files for the BOP server.
- `lab/run_revision_experiments.sh`: first-round prototype controls (pooled, per-object, wrong dataset, generic foreground, ViT-B).
- `lab/eval_bop_ap.py`: local COCO-style mask AP with image-level bootstrap intervals.
- `lab/paired_bootstrap.py`: paired image-level bootstrap of AP differences between variants.
- `lab/aggregate_revision2.py`: summary tables.
- `lab/recover_gt_ids.py`: rebuilds ITODD test labels from `test_targets_bop19.json` for single-object images.
- `lab/render_level0_templates.py` and `lab/render_templates_level.py`: Pyrender template rendering.

Set `PRISMA_BOP_ROOT` to your BOP data root and `PY` to your Python interpreter before running the shell scripts.
The template seed is selected with `template_seed=<k>`, and the prototype controls with `prototype_mode=pooled|per_object|wrong|generic|present|absent`.
