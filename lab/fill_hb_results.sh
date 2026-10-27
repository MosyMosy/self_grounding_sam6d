#!/usr/bin/env bash
# Add HB predictions to every revision folder, then write BOP upload names.
# HB has no public scene_gt, so this script does not run local evaluation.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}
ROOT=${PRISMA_BOP_ROOT:-./data/prisma_bop}
LOG=log/hb_fill.log
mkdir -p log
exec >>"$LOG" 2>&1

export_one() {
  local exp="$1" method="$2"
  "$PY" - "$exp" "$method" << 'PY'
import gzip, json, sys
from pathlib import Path
exp, method = sys.argv[1], sys.argv[2]
folder = Path("log") / exp
splits = {
    "lmo": "test",
    "tless": "test-primesense",
    "tudl": "test",
    "icbin": "test",
    "itodd": "test",
    "hb": "test-primesense",
    "ycbv": "test",
}
for dataset, split in splits.items():
    src = folder / f"result_{dataset}.json"
    if not src.exists():
        print(f"MISSING {src}")
        continue
    dest = folder / f"{method}_{dataset}-{split}.json"
    payload = src.read_bytes()
    dest.write_bytes(payload)
    with gzip.open(dest.with_suffix(".json.gz"), "wb", compresslevel=9) as handle:
        handle.write(payload)
    n = json.loads(payload)
    print(f"WROTE {dest.name} dets={len(n)} gz={dest.with_suffix('.json.gz').stat().st_size}")
PY
}

run_hb() {
  local exp="$1" mode="$2" model="$3" method="$4"
  echo "===== $(date -Is) HB START $exp mode=$mode model=$model ====="
  if ! CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$PY" run_inference.py \
      user.local_root_dir="$ROOT" \
      model=ISM_sam_prompt \
      prompt_mode=self_grounding \
      weight_scores=True \
      model.onboarding_config.rendering_type=pyrender \
      prototype_mode="$mode" \
      model.descriptor_model.model_name="$model" \
      dataset_name=hb \
      name_exp="$exp" \
      machine.trainer.strategy=auto \
      machine.trainer.precision=32 \
      machine.num_workers=2; then
    echo "FAIL inference $exp hb"
    return 1
  fi
  echo "===== $(date -Is) HB DONE $exp ====="
  export_one "$exp" "$method"
}

fail=0
# Repeat 3's HB file was produced while detections were being dropped.
run_hb rev_pooled_r3 pooled dinov2_vitl14 pooledr3 || fail=1
run_hb rev_generic generic dinov2_vitl14 generic || fail=1
run_hb rev_wrong wrong dinov2_vitl14 wrongset || fail=1
run_hb rev_vitb pooled dinov2_vitb14 vitb || fail=1
run_hb rev_per_object per_object dinov2_vitl14 perobject || fail=1
run_hb rev_shuffled shuffled dinov2_vitl14 shuffled || fail=1

# Repeats 1 and 2 already have a full HB result. Name their upload files too.
export_one rev_pooled_r1 pooledr1 || fail=1
export_one rev_pooled_r2 pooledr2 || fail=1
echo "HB FILL FINISHED fail=$fail $(date -Is)"
exit "$fail"
