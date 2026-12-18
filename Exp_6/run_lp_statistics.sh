#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON_BIN:-python3}"
GPUS=1; EPOCHS=300; BATCH_SIZE=256; WORKERS=4; DRY_RUN=0
SEEDS=(0 1 2 3 4)
DATASETS=(Giga_SSVEP NEMAR_BigP3BCI BCI-IV-2a SEED-V Tsinghua-RSVP)
MODELS=(eegnet deep4net sparcnet eegconformer)
while [[ $# -gt 0 ]]; do
 case "$1" in
  --gpus) GPUS="${2:?}"; shift 2;; --epochs) EPOCHS="${2:?}"; shift 2;;
  --batch-size) BATCH_SIZE="${2:?}"; shift 2;; --workers) WORKERS="${2:?}"; shift 2;;
  --dataset) DATASETS=("${2:?}"); shift 2;; --model) MODELS=("${2:?}"); shift 2;;
  --dry-run) DRY_RUN=1; shift;;
  --help|-h) echo 'Usage: bash run_lp_statistics.sh [--gpus 1|2|4] [--epochs N] [--batch-size N] [--workers N] [--dataset NAME] [--model NAME] [--dry-run]'; exit 0;;
  *) echo "Unknown option: $1" >&2; exit 2;;
 esac
done
case "$GPUS" in 1|2|4) ;; *) echo 'Invalid GPU count' >&2; exit 2;; esac
if (( DRY_RUN == 0 )); then
 AVAILABLE_GPUS="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"
 (( GPUS <= AVAILABLE_GPUS )) || { echo 'Insufficient GPUs' >&2; exit 2; }
fi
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
DEVICES="${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 "$((GPUS-1))")}"; index=0
for seed in "${SEEDS[@]}"; do for target in sub label; do for model in "${MODELS[@]}"; do for dataset in "${DATASETS[@]}"; do
 index=$((index+1));prefix="$ROOT/Result_Statistics/seed_$seed/Results/${model}_${dataset}_${target}"
 echo "[$index] seed=$seed model=$model dataset=$dataset target=$target output=$prefix"
 run_status || continue
 (( DRY_RUN == 0 )) || continue
 STATISTICS_SEED="$seed" CUDA_VISIBLE_DEVICES="$DEVICES" PYTHONUNBUFFERED=1 "$PYTHON_BIN" -m torch.distributed.run --nproc_per_node="$GPUS" "$ROOT/statistics_baseline_runner.py" --distributed --target "$target" --model "$model" --dataset "$dataset" --seed "$seed" --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --workers "$WORKERS"
done; done; done; done
echo "Scheduled $index runs."
