#!/usr/bin/env bash
# End-to-end Braindecode population baselines.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"


GPUS=1
EPOCHS=300
BATCH_SIZE=256
WORKERS=4

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus) GPUS="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --help|-h)
      echo "Usage: bash run_all.sh [--gpus 1|2|4] [--epochs N] [--batch-size N] [--workers N]"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

case "$GPUS" in
  1|2|4) ;;
  *) echo "--gpus must be 1, 2, or 4, received: $GPUS" >&2; exit 2 ;;
esac
AVAILABLE_GPUS="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"
if (( GPUS > AVAILABLE_GPUS )); then
  echo "Requested $GPUS GPU(s), but only $AVAILABLE_GPUS GPU(s) are visible." >&2
  exit 2
fi
CUDA_DEVICES="$(seq -s, 0 "$(( GPUS - 1 ))")"

DATASETS=(Giga_SSVEP NEMAR_BigP3BCI BCI-IV-2a SEED-V Tsinghua-RSVP)
MODELS=(eegnet deep4net sparcnet eegconformer)
TARGETS=(sub label)
TOTAL_RUNS=$(( ${#DATASETS[@]} * ${#MODELS[@]} * ${#TARGETS[@]} ))
RUN_INDEX=0

echo "[baseline] end_to_end | cuda=$CUDA_DEVICES | gpus=$GPUS | epochs=$EPOCHS | per_process_batch_size=$BATCH_SIZE"
for target in "${TARGETS[@]}"; do
  for model in "${MODELS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
      RUN_INDEX=$(( RUN_INDEX + 1 ))
      echo "[baseline] [$RUN_INDEX/$TOTAL_RUNS] START target=$target model=$model dataset=$dataset"
      CUDA_VISIBLE_DEVICES="$CUDA_DEVICES" PYTHONUNBUFFERED=1 \
        python -m torch.distributed.run --nproc_per_node="$GPUS" run_baseline.py \
        --distributed --target "$target" --model "$model" --dataset "$dataset" \
        --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --workers "$WORKERS"
      echo "[baseline] [$RUN_INDEX/$TOTAL_RUNS] DONE  target=$target model=$model dataset=$dataset"
    done
  done
done
echo "[baseline] completed all $TOTAL_RUNS runs."
