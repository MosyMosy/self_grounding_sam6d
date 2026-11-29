#!/usr/bin/env bash
# Table B.3 (prompts and proposals per image): Pyrender level-0 templates, DINOv2 ViT-L, fp32, batch 1.
# PRISMA_PEAK_MEM=1 makes model/detector.py log per image: runtime, peak memory, #prompts, #proposals, #detections
# to log/<exp>/result_<dataset>_peakmem.tsv. Then: python lab/prompt_counts_table.py --out results/rev4/prompt_counts
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}; ROOT=${PRISMA_BOP_ROOT:-./data/prisma_bop}
declare -A V=( [sam6d]="prompt_mode=grid weight_scores=False prototype_mode=pooled"
  [mpg]="prompt_mode=normal weight_scores=False prototype_mode=pooled"
  [mpg_sg]="prompt_mode=self_grounding weight_scores=False prototype_mode=pooled"
  [full]="prompt_mode=self_grounding weight_scores=True prototype_mode=pooled" )
for ds in lmo tless tudl icbin itodd hb ycbv; do for v in full sam6d mpg mpg_sg; do
  exp=t7_${v}_fp32
  [[ -f log/$exp/result_${ds}_peakmem.tsv ]] && continue
  PRISMA_PEAK_MEM=1 $PY run_inference.py user.local_root_dir=$ROOT model=ISM_sam_prompt ${V[$v]} \
    model.onboarding_config.rendering_type=pyrender model.descriptor_model.model_name=dinov2_vitl14 \
    dataset_name=$ds name_exp=$exp machine.trainer.strategy=auto machine.trainer.precision=32 machine.num_workers=4
done; done
mkdir -p results/rev4 && $PY lab/prompt_counts_table.py --out results/rev4/prompt_counts
