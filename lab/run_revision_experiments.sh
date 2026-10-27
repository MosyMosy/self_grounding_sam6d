#!/usr/bin/env bash
# Revision experiments for PR-D-26-00740.
# 1. Main pooled setting, three repeats (ViT-L + SAM-H + CW)
# 2. Prototype controls: per-object, shuffled, generic foreground, wrong dataset
# 3. Descriptor backbone check: DINOv2-B, pooled
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}
ROOT=${PRISMA_BOP_ROOT:-./data/prisma_bop}
DATASETS=(lmo tless tudl icbin itodd hb ycbv)
LOG=log/revision_experiments.log
mkdir -p log/revision_metrics
exec > >(tee -a "$LOG") 2>&1

run_one() {
  local exp="$1"
  local mode="$2"
  local model="$3"
  local ds="$4"
  local pred="log/${exp}/result_${ds}.json"
  local metric="log/revision_metrics/${exp}_${ds}.json"
  if [[ -f "$metric" ]]; then
    echo "SKIP $exp $ds (metric exists)"
    return 0
  fi
  echo "===== $(date -Is) START $exp mode=$mode model=$model dataset=$ds ====="
  if ! CUDA_VISIBLE_DEVICES=0 "$PY" run_inference.py \
      user.local_root_dir="$ROOT" \
      model=ISM_sam_prompt \
      prompt_mode=self_grounding \
      weight_scores=True \
      model.onboarding_config.rendering_type=pyrender \
      prototype_mode="$mode" \
      model.descriptor_model.model_name="$model" \
      dataset_name="$ds" \
      name_exp="$exp" \
      machine.trainer.strategy=auto \
      machine.trainer.precision=32 \
      machine.num_workers=4; then
    echo "FAIL inference $exp $ds"
    return 1
  fi
  if ! "$PY" lab/eval_bop_ap.py \
      --pred "$pred" \
      --dataset "$ds" \
      --root "$ROOT/BOP" \
      --bootstrap 1000 \
      --out "$metric"; then
    echo "FAIL eval $exp $ds"
    return 1
  fi
  echo "===== $(date -Is) DONE $exp $ds ====="
}

fail=0
for run in r1 r2 r3; do
  for ds in "${DATASETS[@]}"; do
    run_one "rev_pooled_${run}" pooled dinov2_vitl14 "$ds" || fail=1
  done
done
for mode in per_object shuffled generic wrong; do
  for ds in "${DATASETS[@]}"; do
    run_one "rev_${mode}" "$mode" dinov2_vitl14 "$ds" || fail=1
  done
done
for ds in "${DATASETS[@]}"; do
  run_one rev_vitb pooled dinov2_vitb14 "$ds" || fail=1
done

echo "FINISHED fail=$fail $(date -Is)"
exit "$fail"
