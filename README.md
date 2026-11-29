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

Pattern Recognition revision (PR-D-26-00740, 2026), branch `main`.

### Environment

- Revision experiments (Sec. 4.6 controls, seeded template subsets, Fig. 7a benchmark): one NVIDIA GeForce RTX 5090,
  Python 3.9.16, PyTorch 2.8.0+cu128 (CUDA 12.8), torchvision 0.23.0, pytorch-lightning 1.9.5, hydra-core 1.3.2,
  numpy 2.0.2, pycocotools 2.0.11, fp32. xFormers was **not** installed: `model/DinoV2_modified/layers/attention.py`
  falls back to `torch.nn.functional.scaled_dot_product_attention`. `environment.yml` still lists the original
  setup (PyTorch 2.5.1 / CUDA 11.8 + xFormers).
- Main BOP tables (Tables 1-3) and their runtimes: one NVIDIA RTX A6000; the exact package versions of those runs were not recorded (`environment.yml` is the environment file of that code version).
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
| Table 1 (`tab:bop_seg`), Table B.1 (`tab:all_details_seg`) | the `run_inference.py` loops in "Evaluation on BOP Datasets" above (SAM6D rows: `prompt_mode=grid`; SAM6D^f: `model=ISM_fastsam`, see `exp.sh`); AP from the BOP server | `log/<name_exp>/result_<dataset>.json` |
| Table 3 (`tab:bop_det`) | same predictions; boxes are derived from the masks; `lab/to_detection.py` strips the masks for the detection upload (edit `json_directory` in the script) | detection JSONs next to the inputs |
| Table 2 (`tab:bop_pos`) | masks of Table 1 passed to the pose estimators named in the table; the pose stage is not part of this repository | - |
| Table 4 (`tab:controls`) pooled/per-object/wrong/generic/ViT-B rows, Table B.2 (`tab:controls_ci`) | `bash lab/run_revision_experiments.sh` (inference + `lab/eval_bop_ap.py --bootstrap 1000`), then for each `<ds>` in `lmo tless tudl icbin itodd ycbv`: `$PY lab/paired_bootstrap.py --dataset <ds> --root $PRISMA_BOP_ROOT/BOP --variant pooled=log/rev_pooled_r1/result_<ds>.json --variant per_object=log/rev_per_object/result_<ds>.json --variant shuffled=log/rev_shuffled/result_<ds>.json --variant wrong=log/rev_wrong/result_<ds>.json --variant generic=log/rev_generic/result_<ds>.json --variant vitb=log/rev_vitb/result_<ds>.json --pair per_object-pooled --pair shuffled-pooled --pair wrong-pooled --pair generic-pooled --pair vitb-pooled --pair shuffled-per_object --bootstrap 1000 --seed 0 --out results/controls_paired/<ds>.json` | `log/revision_metrics/<exp>_<ds>.json`, `results/controls_paired/<ds>.json` |
| Table 4 present/absent rows, matched wrong-dataset Δ | `bash lab/run_revision2.sh 2 2`, then `$PY lab/wrong_dataset_delta4.py results/rev3/wrong_paired` and `$PY lab/fill_present_absent.py` (reads `results/rev3/summary.json`, `results/rev3/wrong_paired/delta4_summary.json`, `results/hb_results.md`; `PRISMA_RESULTS` overrides `results/`) | `results/rev3/paired/`, `results/rev3/summary.{txt,json}`, table rows on stdout |
| Level-0 ablation SAM6D / MPG / MPG+SG / full | `bash lab/run_revision2.sh 1 1` (per-object rerun: `3 3`) | `results/rev3/summary.{txt,json}` |
| Table 5 (`tab:pyrender_main`) | `bash lab/run_revision2.sh 4 5`, then `$PY lab/fill_seed_table.py` (add `--level0` for the level-0 variant; `--apply main.tex` writes the table into a manuscript copy) | `results/rev2/summary.{txt,json}`, table on stdout |
| Table B.3 (`tab:prompt_counts`, prompts and proposals per image) | `bash lab/prompt_counts_run.sh` (Pyrender level 0, ViT-L, fp32; `PRISMA_PEAK_MEM=1` makes `model/detector.py` log per-image #prompts, #proposals and #detections to `log/t7_<variant>_fp32/result_<ds>_peakmem.tsv`), which ends with `$PY lab/prompt_counts_table.py --out results/rev4/prompt_counts` | `results/rev4/prompt_counts.{txt,json}`, `results/rev4/prompt_counts_rows.tex` |
| HB scores (all revision tables) | `bash lab/run_revision2.sh 6 6`, (HB prediction export for the first-round controls: `bash lab/fill_hb_results.sh`); upload to the BOP server | `log/<exp>/*_hb-test-primesense.json` |
| ITODD ground truth (Sec. 4.6) | `$PY lab/recover_gt_ids.py itodd_single` | ITODD `scene_gt` files under `$PRISMA_BOP_ROOT/BOP/itodd` |
| CIs only | `bash lab/run_revision2.sh bootstrap` | `results/rev{2,3}/` |

`results/` is relative to the repository root (`REV2_RESULTS`, `REV3_RESULTS` override it). `--dry-run` prints every command.

### Figures

The figure scripts below (except the two noted) write their PDF to the parent directory of the repository
(the manuscript folder: `ROOT = lab/../..`). Run them from the repository root. Except Fig. 5 and Fig. 7a, the plotted
values are typed into the scripts from the paper's runs (threshold and view-count sweeps, CW ablation, stage timings);
the sweep runs themselves are the `run_inference.py` commands above with the corresponding config value changed.

| Figure | Command | Output |
|---|---|---|
| Fig. 1 `acc_time.pdf` | `$PY lab/acc_time.py` | `../acc_time.pdf` |
| Fig. 2 `similar_objects_t.png` | no script (illustration) | - |
| Fig. 3a-c `main_fig_{a,b,c}.pdf` | `$PY lab/fix_main_fig_text.py && $PY lab/verify_main_fig_graphics.py && $PY lab/crop_main_fig.py` (input `../Main_fig.pdf`) | `../main_fig_{a,b,c}.pdf` |
| Fig. 4 `prompt_compare.png` | `$PY lab/fix_prompt_compare_label.py` (label fix of the existing image) | `../prompt_compare.png` |
| Fig. 5 `qualitative.pdf` | `$PY lab/qualitative_fig.py render` | `../qualitative.pdf` |
| Fig. 6a `sim_threshold.pdf` | `$PY lab/sim_threshold.py` | `./sim_threshold.pdf` (current directory) |
| Fig. 6b `sg_threshold.pdf` | `$PY lab/sg_threshold.py` | `./sg_threshold.pdf` (current directory) |
| Fig. 7a `inference_memory_comparison.pdf` | for `bb` in `dinov2_vitl14 dinov2_vitb14`: `$PY lab/SG_benchmark_scene.py --dataset lmo --backbone $bb --n 100 --out results/rev4/sg_scene_lmo_$bb.tsv > results/rev4/sg_scene_lmo_$bb.log`; then `PRISMA_PAPER=.. $PY lab/SG_scene_plot.py` | `$PRISMA_PAPER/inference_memory_comparison.pdf` |
| Fig. 7b `time_components.pdf` | `$PY lab/time_components.py` | `../time_components.pdf` |
| Fig. B.1 `rebuttal_sim_thr.pdf`, Fig. B.3 `G_Dino.pdf` | no script in this repository | - |
| Fig. B.2a `num_templates.pdf` | `$PY lab/num_templates.py` | `../num_templates.pdf` |
| Fig. B.2b `prompt_quality.pdf` | `$PY lab/prompt_quality.py` | `../prompt_quality.pdf` |
| Fig. B.4 `cw_effect.pdf` | `$PY lab/CW_plot.py` | `../cw_effect.pdf` |
| Graphical abstract | `PRISMA_PAPER=.. $PY lab/make_graphical_abstract.py` (needs `prompt_compare_orig.png` in `$PRISMA_PAPER`; values of Table 1) | `$PRISMA_PAPER/graphicalabstract_fixed.{pdf,png}` |

Fig. 7a backbone cost: `lab/SG_complexity.py` (which produced `model_performance.tsv`) times the SG layer without
grounding information (`g_info=None`), i.e. with SG inactive, and is superseded by `lab/SG_benchmark_scene.py`,
which times `encode_full_size(image, g_info)` at the operating point with SG on and off:
`$PY lab/SG_benchmark_scene.py --dataset lmo --backbone dinov2_vitl14 --n 100 --out <tsv>`.
`model_performance_2025-06_unknown_gpu.tsv` keeps the earlier measurement (GPU not recorded).
The Fig. 7a numbers in the paper come from the `SG_benchmark_scene.py` runs in the table above (one RTX 5090, fp32,
median over 100 LM-O test images); `SG_complexity_plot.py` is the superseded plot of `model_performance.tsv`.

`PRISMA_PAPER` (default `.`) is the folder where `SG_scene_plot.py` and `make_graphical_abstract.py` read and
write manuscript files; `PRISMA_RESULTS` (default `results`) is the results root of the fill/plot scripts.
