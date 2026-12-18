#!/usr/bin/env bash
# Run paired pretrained/random-initialized linear probes over five seeds.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
GPUS=2
EPOCHS=500
BATCH_SIZE=""
WORKERS=4
DRY_RUN=0
SEEDS=(0 1 2 3 4)
DATASETS=(Giga_SSVEP NEMAR_BigP3BCI BCI-IV-2a SEED-V Tsinghua-RSVP)
MODELS=(biot eegpt labram cbramod reve)
MODES=(sub label)
INITIALIZATIONS=(pretrained random_init)
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus) GPUS="${2:?}"; shift 2;;
    --epochs) EPOCHS="${2:?}"; shift 2;;
    --batch-size) BATCH_SIZE="${2:?}"; shift 2;;
    --workers) WORKERS="${2:?}"; shift 2;;
    --model) MODELS=("${2:?}"); shift 2;;
    --dataset) DATASETS=("${2:?}"); shift 2;;
    --dry-run) DRY_RUN=1; shift;;
    --help|-h)
      echo "Usage: bash run_lp_statistics.sh [--gpus 1|2|4] [--epochs N] [--batch-size N] [--workers N] [--model MODEL] [--dataset DATASET] [--dry-run]"
      exit 0;;
    *) echo "Unknown argument: $1" >&2; exit 2;;
  esac
done
case "$GPUS" in
  1) CUDA_DEVICES="0";;
  2) CUDA_DEVICES="2,3";;
  4) CUDA_DEVICES="0,1,2,3";;
  *) echo "--gpus must be 1, 2, or 4" >&2; exit 2;;
esac
[[ -n "$BATCH_SIZE" ]] || BATCH_SIZE=$((256 * GPUS))
TOTAL=$(( ${#SEEDS[@]} * ${#DATASETS[@]} * ${#MODELS[@]} * ${#MODES[@]} * ${#INITIALIZATIONS[@]} ))
# A completed run must have a checkpoint and a final, numeric test BA.
run_status() {
  if [[ -s "$prefix.pt" ]] && awk '/^Test metrics / {test=1; next} test && /^ba: *[-+0-9.eE]+[[:space:]]*$/ {ok=1} END {exit !ok}' "$prefix.log" 2>/dev/null; then
    echo "[SKIP completed] $prefix"
    return 1
  fi
  if [[ -e "$prefix.log" || -e "$prefix.pt" ]]; then
    if (( DRY_RUN )); then
      echo "[RETRY incomplete, dry-run] $prefix"
    else
      local archive="$prefix.incomplete.$(date +%Y%m%d_%H%M%S).$$"
      mkdir -p "$archive"
      [[ ! -e "$prefix.log" ]] || mv -- "$prefix.log" "$archive/"
      [[ ! -e "$prefix.pt" ]] || mv -- "$prefix.pt" "$archive/"
      echo "[RETRY incomplete] Previous files saved in $archive"
    fi
  else
    echo "[RUN pending] $prefix"
  fi
  return 0
}
index=0
for seed in "${SEEDS[@]}"; do
  for dataset in "${DATASETS[@]}"; do
    for model in "${MODELS[@]}"; do
      for mode in "${MODES[@]}"; do
        for initialization in "${INITIALIZATIONS[@]}"; do
          index=$((index + 1))
          directory=LinearProbe
          [[ "$initialization" != random_init ]] || directory=RandomInit
          prefix="$SCRIPT_DIR/Result_Statistics/seed_${seed}/${directory}/${model}_${dataset}_${mode}"
          echo "[$index/$TOTAL] seed=$seed initialization=$initialization model=$model dataset=$dataset mode=$mode output=$prefix"
          run_status || continue
          if (( DRY_RUN )); then continue; fi
          CUDA_VISIBLE_DEVICES="$CUDA_DEVICES" PYTHONUNBUFFERED=1 EXP1_OUTPUT_PREFIX="$prefix" \
            "$PYTHON_BIN" -c 'import os, torch, cached_lp; from pathlib import Path; a=cached_lp.parse_args(); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed) if torch.cuda.is_available() else None; cached_lp.main(a, Path(os.environ["EXP1_OUTPUT_PREFIX"]))' \
            --seed "$seed" --initialization "$initialization" --model "$model" --dataset "$dataset" --mode "$mode" \
            --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --workers "$WORKERS"
        done
      done
    done
  done
done
echo "Completed $TOTAL runs."
