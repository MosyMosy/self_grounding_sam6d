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

                                                              

## Reproducing the revised paper

Pattern Recognition revision (PR-D-26-00740, 2026), branch `revision-pr-2026`.

### Environment

- Revision experiments (Sec. 4.6 controls, seeded template subsets, Fig. 7a benchmark): one NVIDIA GeForce RTX 5090,
  Python 3.9.16, PyTorch 2.8.0+cu128 (CUDA 12.8), torchvision 0.23.0, pytorch-lightning 1.9.5, hydra-core 1.3.2,
  numpy 2.0.2, pycocotools 2.0.11, fp32. xFormers was **not** installed: `model/DinoV2_modified/layers/attention.py`
  falls back to `torch.nn.functional.scaled_dot_product_attention`. `environment.yml` still lists the original
  setup (PyTorch 2.5.1 / CUDA 11.8 + xFormers).
- Main BOP tables (Tables 1-3) and their runtimes: one NVIDIA RTX A6000, environment of `environment.yml`.
- Figure scripts: CPU only (matplotlib; PyMuPDF for the Fig. 3 scripts).

Set the data root and interpreter before running the shell scripts (no absolute paths are hard-coded):

```
export PRISMA_BOP_ROOT=/path/to/prisma_bop   # contains BOP/<dataset>/...
export PY=python
```

`configs/user/default.yaml` holds the original default `local_root_dir`; the revision scripts override it with
`user.local_root_dir=$PRISMA_BOP_ROOT`.

### Tables

| Paper item | Command | Output |
|---|---|---|
| Tables 1-3 (`tab:bop_seg`, `tab:bop_pos`, `tab:bop_det`), Table B.1 (`tab:all_details_seg`) | the `run_inference.py` loops in "Evaluation on BOP Datasets" above (SAM6D rows: `prompt_mode=grid`; SAM6D^f: `model=ISM_fastsam`, see `exp.sh`); scores from the BOP server | `log/<name_exp>/result_<dataset>.json` |
| Table 4 (`tab:controls`) pooled/per-object/wrong/generic/ViT-B rows, Table B.2 (`tab:controls_ci`) | `bash lab/run_revision_experiments.sh` (inference + `lab/eval_bop_ap.py --bootstrap 1000`), then per dataset `$PY lab/paired_bootstrap.py --dataset <ds> --root $PRISMA_BOP_ROOT/BOP --variant pooled=log/rev_pooled_r1/result_<ds>.json --variant per_object=... --pair per_object-pooled ... --bootstrap 1000 --seed 0 --out <dir>/<ds>.json` | `log/revision_metrics/<exp>_<ds>.json`, `<dir>/<ds>.json` |
| Table 4 present/absent rows (pending) | `bash lab/run_revision2.sh 2 2`; wrong-dataset Delta4: `$PY lab/wrong_dataset_delta4.py results/rev3/wrong_paired` | `results/rev3/paired/`, `results/rev3/summary.{txt,json}` |
| Level-0 ablation SAM6D / MPG / MPG+SG / full | `bash lab/run_revision2.sh 1 1` (per-object rerun: `3 3`) | `results/rev3/summary.{txt,json}` |
| Table 5 (`tab:pyrender_main`, pending) | `bash lab/run_revision2.sh 4 5` | `results/rev2/summary.{txt,json}` |
| HB scores (all revision tables) | `bash lab/run_revision2.sh 6 6`, (HB prediction export for the first-round controls: `bash lab/fill_hb_results.sh`); upload to the BOP server | `log/<exp>/*_hb-test-primesense.json` |
| ITODD ground truth (Sec. 4.6) | `$PY lab/recover_gt_ids.py itodd_single` | ITODD `scene_gt` files under `$PRISMA_BOP_ROOT/BOP/itodd` |
| CIs only | `bash lab/run_revision2.sh bootstrap` | `results/rev{2,3}/` |

`results/` is relative to the repository root (`REV2_RESULTS`, `REV3_RESULTS` override it). `--dry-run` prints every command.

### Figures

The figure scripts below (except the two noted) write their PDF to the parent directory of the repository
(the manuscript folder: `ROOT = lab/../..`). Run them from the repository root.

| Figure | Command | Output |
|---|---|---|
| Fig. 1 `acc_time.pdf` | `$PY lab/acc_time.py` | `../acc_time.pdf` |
| Fig. 2 `similar_objects_t.png` | no script (illustration) | - |
| Fig. 3a-c `main_fig_{a,b,c}.pdf` | `$PY lab/fix_main_fig_text.py && $PY lab/verify_main_fig_graphics.py && $PY lab/crop_main_fig.py` (input `../Main_fig.pdf`) | `../main_fig_{a,b,c}.pdf` |
| Fig. 4 `prompt_compare.png` | `$PY lab/fix_prompt_compare_label.py` (label fix of the existing image) | `../prompt_compare.png` |
| Fig. 5 `qualitative.pdf` | `$PY lab/qualitative_fig.py render` | `../qualitative.pdf` |
| Fig. 6a `sim_threshold.pdf` | `$PY lab/sim_threshold.py` | `./sim_threshold.pdf` (current directory) |
| Fig. 6b `sg_threshold.pdf` | `$PY lab/sg_threshold.py` | `./sg_threshold.pdf` (current directory) |
| Fig. 7a `inference_memory_comparison.pdf` | `$PY lab/SG_complexity_plot.py` (reads `model_performance.tsv`) | `../inference_memory_comparison.pdf` |
| Fig. 7b `time_components.pdf` | `$PY lab/time_components.py` | `../time_components.pdf` |
| Fig. B.1 `rebuttal_sim_thr.pdf`, Fig. B.3 `G_Dino.pdf` | no script in this repository | - |
| Fig. B.2a `num_templates.pdf` | `$PY lab/num_templates.py` | `../num_templates.pdf` |
| Fig. B.2b `prompt_quality.pdf` | `$PY lab/prompt_quality.py` | `../prompt_quality.pdf` |
| Fig. B.4 `cw_effect.pdf` | `$PY lab/CW_plot.py` | `../cw_effect.pdf` |
| Graphical abstract | `$PY lab/fix_graphical_abstract.py` | `../graphicalabstract_fixed.pdf` |

Fig. 7a backbone cost: `lab/SG_complexity.py` (which produced `model_performance.tsv`) times the SG layer without
grounding information (`g_info=None`), i.e. with SG inactive, and is superseded by `lab/SG_benchmark_scene.py`,
which times `encode_full_size(image, g_info)` at the operating point with SG on and off:
`$PY lab/SG_benchmark_scene.py --dataset lmo --backbone dinov2_vitl14 --n 100 --out <tsv>`.
`model_performance_2025-06_unknown_gpu.tsv` keeps the earlier measurement (GPU not recorded).

TODO: exact command and output file of the regenerated Fig. 7a (`SG_benchmark_scene.py` runs + plotting script).
