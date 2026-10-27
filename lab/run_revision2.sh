#!/usr/bin/env bash
# Revision round 3 queue (PR-D-26-00740): Pyrender protocol, RTX 5090.
# Ordered per the Round-2 mock review: cheapest, most valuable runs first.
#
# Variants (inference settings otherwise identical to lab/run_revision_experiments.sh pooled runs:
# model=ISM_sam_prompt, rendering_type=pyrender, dinov2_vitl14, precision 32, strategy auto):
#   sam6d      : prompt_mode=grid            weight_scores=False prototype_mode=pooled  (32x32 grid prompts)
#   mpg        : prompt_mode=normal          weight_scores=False prototype_mode=pooled
#   mpg_sg     : prompt_mode=self_grounding  weight_scores=False prototype_mode=pooled
#   full       : prompt_mode=self_grounding  weight_scores=True  prototype_mode=pooled  (MPG+SG+CW)
#   present    : full model, prompts from the per-image targets of test_targets_bop19.json
#   absent     : full model, an equal number of seeded absent objects (absent_seed=0)
#   per_object : full model, one prototype per object, prompts unioned
# Run-time env differences w.r.t. run_revision_experiments.sh: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# (allocator only; the ITODD retries of rev_pooled_r1..r3 used it after an OOM). Outputs are unaffected.
#
# Template views
#   level 0 ("_l0"): template_seed unset (config default null) = the original view set used by rev_pooled_r1.
#   seeds ("_s<k>"): template_seed=k, 42 of the 162 level-1 Pyrender views drawn with np.random.RandomState(k);
#                    descriptor caches in templates_pyrender/<ds>/views_level1_n42_seed<k>/.
#
# Output layout
#   predictions : Code/log/rev3_<variant>_l0/result_<ds>.json      Code/log/rev2_<variant>_s<k>/result_<ds>.json
#   metrics     : Code/log/revision_metrics/rev3_<variant>_l0_<ds>.json, .../rev2_<variant>_s<k>_<ds>.json
#   paired CIs  : revision/results/rev3/paired/<ds>.json + revision/results/rev3/summary.{txt,json}  (level 0)
#                 revision/results/rev2/paired/<ds>.json + revision/results/rev2/summary.{txt,json}  (seeds)
#   HB upload   : Code/log/<exp>/<exp without underscores>_hb-test-primesense.json(.gz)  (submission by orchestrator)
# The full model at level 0 is NOT rerun: Code/log/rev_pooled_r1 (+ revision_metrics/rev_pooled_r1_<ds>.json).
#
# Queue. GPU-time estimates: measured wall clock from log/revision_experiments.log (RTX 5090) where available.
#   full, level 0, 6 datasets: lmo 4 + tless 12.5 + tudl 5.5 + icbin 2.5 + itodd 34 + ycbv 18 min = ~1.3 h
#   per_object, level 0: lmo 17 + tless 95 + tudl 23 + icbin 4 min = ~2.3 h; itodd ~68, ycbv ~45 min
#   HB: pooled ~4 min, per_object ~17 min.
#   SAM6D (grid prompts) has never been timed in this pipeline: its estimate below is an assumption.
#   1  level 0: sam6d, mpg, mpg_sg on 6 datasets + paired CIs (full = rev_pooled_r1)
#        est. mpg, mpg_sg <= ~1.3 h each (bounded by full); sam6d unmeasured (assume 1-3 h)  -> ~3.6-5.6 h
#   2  level 0: present, absent on tless, tudl, itodd, ycbv (+ HB predictions/upload files) + paired CIs
#        est. between pooled (~1.2 h) and per_object (~3.9 h) per variant on these 4 datasets -> ~2.4-7.8 h
#   3  level 0: per_object rerun on lmo, tless, tudl, icbin with the current code             -> ~2.3 h
#   4  seeds 0-2 (level-1 subsets), full and sam6d, 6 datasets (renders missing level-1 views first)
#        est. ~1.3 h per full run x 3 + sam6d x 3                                              -> ~7-13 h
#   5  seeds 0-2, mpg and mpg_sg                                                             -> <= ~7.8 h
#   6  HB predictions + BOP upload files for every run above (no local GT on HB)              -> ~1.5-3 h
#   7  (optional, only when requested explicitly: `7 7`) end-to-end peak GPU memory per image for
#      sam6d/mpg/mpg_sg on lmo. NOT IMPLEMENTED: the inference path does not record
#      torch.cuda.max_memory_allocated (only lab/SG_complexity.py does, for the SG module alone);
#      needs instrumentation of model/detector.py test_step. A6000-equivalent CNOS/CNOS^f timing is out of scope.
# Every step is resumable: finished metrics / predictions / upload files are skipped.
# After steps 1-3 the level-0 paired bootstrap is refreshed; after steps 4-5 the seed bootstrap is refreshed.
#
# Usage: bash lab/run_revision2.sh [--dry-run] [first_step [last_step]]     (default 1 6)
#        bash lab/run_revision2.sh [--dry-run] bootstrap                     (refresh all CIs + summaries)
#   --dry-run : print every command (with SKIP decisions from existing files) and execute nothing;
#               no GPU query, no log file, no directories created.
# Env:   MIN_FREE_MB (default 12000): wait until this much GPU memory is free before each run.
#        ITODD_MIN_FREE_MB (default 24000): same for ITODD (rev_pooled_r2 itodd OOMed at ~23.6 GiB in use).
#        PARITY_CHECK=1: in step 1 also rerun the full model at level 0 on LM-O only (~4 min) as
#                        rev3_full_l0 and compare its AP with rev_pooled_r1_lmo (code-version check).
#        The GPU is shared; this script never touches other processes.
set -u

DRY_RUN=0
POS=()
for a in "$@"; do
  case "$a" in
    --dry-run) DRY_RUN=1 ;;
    *) POS+=("$a") ;;
  esac
done
FIRST=${POS[0]:-1}
LAST=${POS[1]:-6}

cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}
ROOT=${PRISMA_BOP_ROOT:-./data/prisma_bop}
RESULTS2=${REV2_RESULTS:-./results/rev2}
RESULTS3=${REV3_RESULTS:-./results/rev3}
DATASETS=(lmo tless tudl icbin itodd ycbv)
PA_DATASETS=(tless tudl itodd ycbv)        # present / absent (step 2)
PO_DATASETS=(lmo tless tudl icbin)         # per_object rerun (step 3)
FULL_L0=rev_pooled_r1                      # existing full model at level 0
MIN_FREE_MB=${MIN_FREE_MB:-12000}
ITODD_MIN_FREE_MB=${ITODD_MIN_FREE_MB:-24000}
PARITY_CHECK=${PARITY_CHECK:-0}
LOG=log/rev2_queue.log

if (( DRY_RUN )); then
  echo "[dry-run] steps ${FIRST}-${LAST}; nothing is executed"
else
  mkdir -p log/revision_metrics "$RESULTS2/paired" "$RESULTS3/paired"
  exec > >(tee -a "$LOG") 2>&1
fi

# In dry-run mode, predictions that WOULD be produced are recorded so the bootstrap commands are printed too.
declare -A PLANNED=()
pred_ready() { [[ -f "$1" ]] || { (( DRY_RUN )) && [[ -n "${PLANNED[$1]:-}" ]]; }; }
# say MSG: progress line (suppressed in dry-run mode).
say() { (( DRY_RUN )) || echo "$@"; }

# run CMD...: execute, or print in dry-run mode.
run() {
  if (( DRY_RUN )); then
    printf '[dry-run]'; printf ' %q' "$@"; printf '\n'
    return 0
  fi
  "$@"
}

variant_args() {
  case "$1" in
    sam6d)      echo "prompt_mode=grid weight_scores=False prototype_mode=pooled" ;;
    mpg)        echo "prompt_mode=normal weight_scores=False prototype_mode=pooled" ;;
    mpg_sg)     echo "prompt_mode=self_grounding weight_scores=False prototype_mode=pooled" ;;
    full)       echo "prompt_mode=self_grounding weight_scores=True prototype_mode=pooled" ;;
    present)    echo "prompt_mode=self_grounding weight_scores=True prototype_mode=present" ;;
    absent)     echo "prompt_mode=self_grounding weight_scores=True prototype_mode=absent absent_seed=0" ;;
    per_object) echo "prompt_mode=self_grounding weight_scores=True prototype_mode=per_object" ;;
    *) echo "unknown variant $1" >&2; return 1 ;;
  esac
}

wait_for_gpu() {
  local need="$MIN_FREE_MB"
  [[ "${1:-}" == itodd ]] && need="$ITODD_MIN_FREE_MB"
  if (( DRY_RUN )); then
    echo "[dry-run] wait until GPU 0 has >= ${need} MiB free"
    return 0
  fi
  while true; do
    local free
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 | head -1 | tr -d ' ')
    if [[ "$free" =~ ^[0-9]+$ ]] && (( free >= need )); then
      return 0
    fi
    echo "$(date -Is) waiting for GPU memory (free=${free} MiB < ${need})"
    sleep 300
  done
}

# exp_name VARIANT SEED   (SEED "l0" = level 0, template_seed unset)
exp_name() {
  if [[ "$2" == l0 ]]; then echo "rev3_${1}_l0"; else echo "rev2_${1}_s${2}"; fi
}

# run_one VARIANT SEED DATASET   (SEED: l0 | 0 | 1 | 2 ...)
run_one() {
  local variant="$1" seed="$2" ds="$3"
  local exp; exp=$(exp_name "$variant" "$seed")
  local pred="log/${exp}/result_${ds}.json"
  local metric="log/revision_metrics/${exp}_${ds}.json"
  if [[ "$ds" == hb ]]; then
    if pred_ready "$pred"; then echo "SKIP $exp hb (prediction exists)"; export_hb "$exp"; return 0; fi
  else
    [[ -f "$metric" ]] && { echo "SKIP $exp $ds (metric exists)"; return 0; }
  fi
  local seed_arg=()
  [[ "$seed" != l0 ]] && seed_arg=("template_seed=$seed")
  if ! pred_ready "$pred"; then
    wait_for_gpu "$ds"
    say "===== $(date -Is) START $exp dataset=$ds ====="
    local vargs; read -r -a vargs <<< "$(variant_args "$variant")" || return 1
    if ! run env CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$PY" run_inference.py \
        user.local_root_dir="$ROOT" \
        model=ISM_sam_prompt \
        "${vargs[@]}" \
        "${seed_arg[@]}" \
        model.onboarding_config.rendering_type=pyrender \
        model.descriptor_model.model_name=dinov2_vitl14 \
        dataset_name="$ds" \
        name_exp="$exp" \
        machine.trainer.strategy=auto \
        machine.trainer.precision=32 \
        machine.num_workers=4; then
      echo "FAIL inference $exp $ds"
      rm -f "$pred"
      return 1
    fi
    say "===== $(date -Is) DONE inference $exp $ds ====="
    (( DRY_RUN )) && PLANNED[$pred]=1
  fi
  if [[ "$ds" == hb ]]; then
    export_hb "$exp"
    return 0
  fi
  if ! run "$PY" lab/eval_bop_ap.py --pred "$pred" --dataset "$ds" --root "$ROOT/BOP" \
      --bootstrap 1000 --out "$metric"; then
    echo "FAIL eval $exp $ds"
    return 1
  fi
  say "===== $(date -Is) DONE eval $exp $ds ====="
}

# BOP-server upload files for HB (same naming as lab/fill_hb_results.sh: method name without underscores).
export_hb() {
  local exp="$1"
  local src="log/${exp}/result_hb.json"
  local method="${exp//_/}"
  local dest="log/${exp}/${method}_hb-test-primesense.json"
  if [[ -f "$dest.gz" ]]; then echo "SKIP export $dest.gz (exists)"; return 0; fi
  if (( DRY_RUN )); then
    echo "[dry-run] cp $src $dest && gzip -9 -k -f $dest"
    return 0
  fi
  [[ -f "$src" ]] || { echo "FAIL export: missing $src"; return 1; }
  cp "$src" "$dest" && gzip -9 -k -f "$dest" && echo "WROTE $dest(.gz)"
}

# has NAME LIST...: membership test.
has() { local x="$1"; shift; local n; for n in "$@"; do [[ "$n" == "$x" ]] && return 0; done; return 1; }

# Level-0 paired image-level bootstrap: full (= rev_pooled_r1) and every rev3_*_l0 prediction present.
bootstrap_l0() {
  for ds in "${DATASETS[@]}"; do
    local args=() names=() pairs=()
    if pred_ready "log/${FULL_L0}/result_${ds}.json"; then
      args+=(--variant "full=log/${FULL_L0}/result_${ds}.json"); names+=(full)
    fi
    for v in sam6d mpg mpg_sg present absent per_object; do
      local f="log/rev3_${v}_l0/result_${ds}.json"
      if pred_ready "$f"; then args+=(--variant "${v}=${f}"); names+=("$v"); fi
    done
    (( ${#names[@]} >= 2 )) || { echo "bootstrap_l0 $ds: fewer than 2 variants, skipped"; continue; }
    for p in full-sam6d mpg-sam6d mpg_sg-mpg full-mpg_sg mpg_sg-sam6d full-mpg \
             present-absent present-full absent-full per_object-full; do
      has "${p%%-*}" "${names[@]}" && has "${p#*-}" "${names[@]}" && pairs+=(--pair "$p")
    done
    echo "$(date -Is) bootstrap_l0 $ds: ${names[*]}"
    run "$PY" lab/paired_bootstrap.py --dataset "$ds" --root "$ROOT/BOP" "${args[@]}" "${pairs[@]}" \
        --bootstrap 1000 --seed 0 --out "$RESULTS3/paired/${ds}.json" \
      || echo "FAIL bootstrap_l0 $ds"
  done
  run "$PY" lab/aggregate_revision2.py --mode level0 --metrics log/revision_metrics \
      --paired "$RESULTS3/paired" --out "$RESULTS3/summary" || echo "FAIL aggregate level0"
}

# Seed runs: paired bootstrap over every rev2 prediction available for a dataset.
bootstrap_seeds() {
  for ds in "${DATASETS[@]}"; do
    local args=() names=() pairs=()
    local cands=() k
    for k in log/rev2_*_s*/result_"${ds}".json "${!PLANNED[@]}"; do
      [[ "$k" == log/rev2_*_s*/result_"${ds}".json ]] && ! has "$k" "${cands[@]}" && cands+=("$k")
    done
    for f in "${cands[@]}"; do
      pred_ready "$f" || continue
      local exp; exp=$(basename "$(dirname "$f")")
      local name="${exp#rev2_}"
      args+=(--variant "${name}=${f}")
      names+=("$name")
    done
    (( ${#names[@]} >= 2 )) || { echo "bootstrap_seeds $ds: fewer than 2 variants, skipped"; continue; }
    for s in 0 1 2; do
      for p in full-sam6d mpg-sam6d mpg_sg-sam6d mpg_sg-mpg full-mpg_sg full-mpg; do
        local a="${p%%-*}_s${s}" b="${p#*-}_s${s}"
        has "$a" "${names[@]}" && has "$b" "${names[@]}" && pairs+=(--pair "${a}-${b}")
      done
    done
    echo "$(date -Is) bootstrap_seeds $ds: ${names[*]}"
    run "$PY" lab/paired_bootstrap.py --dataset "$ds" --root "$ROOT/BOP" "${args[@]}" "${pairs[@]}" \
        --bootstrap 1000 --seed 0 --out "$RESULTS2/paired/${ds}.json" \
      || echo "FAIL bootstrap_seeds $ds"
  done
  run "$PY" lab/aggregate_revision2.py --mode seeds --metrics log/revision_metrics \
      --paired "$RESULTS2/paired" --out "$RESULTS2/summary" || echo "FAIL aggregate seeds"
}

if [[ "$FIRST" == bootstrap ]]; then
  bootstrap_l0
  bootstrap_seeds
  exit 0
fi

fail=0
step() { (( $1 >= FIRST && $1 <= LAST )); }

if step 1; then
  echo "===== $(date -Is) STEP 1 level 0: sam6d, mpg, mpg_sg (full = ${FULL_L0}) ====="
  for ds in "${DATASETS[@]}"; do
    [[ -f "log/${FULL_L0}/result_${ds}.json" ]] || { echo "MISSING log/${FULL_L0}/result_${ds}.json"; fail=1; }
  done
  for v in sam6d mpg mpg_sg; do
    for ds in "${DATASETS[@]}"; do run_one "$v" l0 "$ds" || fail=1; done
  done
  if [[ "$PARITY_CHECK" == 1 ]]; then
    run_one full l0 lmo || fail=1
    run "$PY" -c 'import json,sys; a=json.load(open(sys.argv[1]))["ap"]; b=json.load(open(sys.argv[2]))["ap"]; print("PARITY lmo rev3_full_l0 %.3f vs rev_pooled_r1 %.3f" % (100*a, 100*b), "OK" if abs(a-b) < 1e-9 else "DIFFERENT")' \
        log/revision_metrics/rev3_full_l0_lmo.json "log/revision_metrics/${FULL_L0}_lmo.json" || fail=1
  fi
  bootstrap_l0
fi
if step 2; then
  echo "===== $(date -Is) STEP 2 level 0: present / absent on ${PA_DATASETS[*]} + hb ====="
  for v in present absent; do
    for ds in "${PA_DATASETS[@]}"; do run_one "$v" l0 "$ds" || fail=1; done
  done
  bootstrap_l0
  for v in present absent; do run_one "$v" l0 hb || fail=1; done
fi
if step 3; then
  echo "===== $(date -Is) STEP 3 level 0: per_object rerun (current code) on ${PO_DATASETS[*]} ====="
  for ds in "${PO_DATASETS[@]}"; do run_one per_object l0 "$ds" || fail=1; done
  bootstrap_l0
fi
if step 4; then
  echo "===== $(date -Is) STEP 4 seeds 0-2: full and sam6d ====="
  wait_for_gpu
  run "$PY" lab/render_templates_level.py "$ROOT" 1 lmo tless tudl icbin itodd ycbv hb || fail=1
  for s in 0 1 2; do
    for v in full sam6d; do
      for ds in "${DATASETS[@]}"; do run_one "$v" "$s" "$ds" || fail=1; done
    done
  done
  bootstrap_seeds
fi
if step 5; then
  echo "===== $(date -Is) STEP 5 seeds 0-2: mpg and mpg_sg ====="
  for s in 0 1 2; do
    for v in mpg_sg mpg; do
      for ds in "${DATASETS[@]}"; do run_one "$v" "$s" "$ds" || fail=1; done
    done
  done
  bootstrap_seeds
fi
if step 6; then
  echo "===== $(date -Is) STEP 6 HB predictions + BOP upload files ====="
  for v in sam6d mpg mpg_sg present absent per_object; do run_one "$v" l0 hb || fail=1; done
  for s in 0 1 2; do
    for v in full sam6d mpg_sg mpg; do run_one "$v" "$s" hb || fail=1; done
  done
fi
if step 7 && [[ "$FIRST" == 7 ]]; then
  echo "STEP 7 (peak GPU memory, sam6d/mpg/mpg_sg on lmo) NOT IMPLEMENTED: the inference path does not record"
  echo "  torch.cuda.max_memory_allocated; instrument model/detector.py test_step first (author decision)."
  fail=1
fi
echo "FINISHED steps ${FIRST}-${LAST} fail=$fail dry_run=$DRY_RUN $(date -Is)"
exit "$fail"
