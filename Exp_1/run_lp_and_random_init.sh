#!/usr/bin/env bash
# Cached pretrained and random-initialized LP on the five current datasets.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
EVALUATION_ROOT="$SCRIPT_DIR"
if [[ ! -d "$EVALUATION_ROOT" ]]; then
  echo "Missing Exp_1 directory: $EVALUATION_ROOT" >&2
  exit 1
fi
export PYTHONPATH="$EVALUATION_ROOT${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
GPUS=2
EPOCHS=500
BATCH_SIZE=""
WORKERS=4

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus) GPUS="${2:?--gpus requires 1, 2, or 4}"; shift 2 ;;
    --epochs) EPOCHS="${2:?--epochs requires a value}"; shift 2 ;;
    --batch-size) BATCH_SIZE="${2:?--batch-size requires a value}"; shift 2 ;;
    --workers) WORKERS="${2:?--workers requires a value}"; shift 2 ;;
    --help|-h)
      echo "Usage: bash run_lp_and_random_init.sh [--gpus 1|2|4] [--epochs N] [--batch-size N] [--workers N]"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

case "$GPUS" in
  1) CUDA_DEVICES="0" ;;
  2) CUDA_DEVICES="2,3" ;;
  4) CUDA_DEVICES="0,1,2,3" ;;
  *) echo "--gpus must be 1, 2, or 4, received: $GPUS" >&2; exit 2 ;;
esac
if [[ -z "$BATCH_SIZE" ]]; then
  BATCH_SIZE=$((256 * GPUS))
fi

DATASETS=(Giga_SSVEP NEMAR_BigP3BCI BCI-IV-2a SEED-V Tsinghua-RSVP)
MODELS=(biot eegpt labram cbramod reve)
MODES=(sub label)
INITIALIZATIONS=(pretrained random_init)
TOTAL_RUNS=$(( ${#DATASETS[@]} * ${#MODELS[@]} * ${#MODES[@]} * ${#INITIALIZATIONS[@]} ))
RUN_INDEX=0

echo "[cached-exp1-lp] gpus=$GPUS cuda=$CUDA_DEVICES epochs=$EPOCHS batch_size=$BATCH_SIZE total_runs=$TOTAL_RUNS"
for dataset in "${DATASETS[@]}"; do
  for model in "${MODELS[@]}"; do
    for mode in "${MODES[@]}"; do
      for initialization in "${INITIALIZATIONS[@]}"; do
        RUN_INDEX=$(( RUN_INDEX + 1 ))
        if [[ "$initialization" == "pretrained" ]]; then
          RESULTS_DIR="$SCRIPT_DIR/Results/LinearProbe"
        else
          RESULTS_DIR="$SCRIPT_DIR/Results/RandomInit"
        fi
        PREFIX="$RESULTS_DIR/${model}_${dataset}_${mode}"
        if [[ -e "$PREFIX.log" || -e "$PREFIX.pt" ]]; then
          echo "Output already exists: $PREFIX.[log|pt]" >&2
          exit 1
        fi
        echo "[cached-exp1-lp] [$RUN_INDEX/$TOTAL_RUNS] START initialization=$initialization model=$model dataset=$dataset mode=$mode"
        CUDA_VISIBLE_DEVICES="$CUDA_DEVICES" \
        PYTHONUNBUFFERED=1 \
        "$PYTHON_BIN" "$SCRIPT_DIR/cached_lp.py" \
          --initialization "$initialization" \
          --model "$model" \
          --dataset "$dataset" \
          --mode "$mode" \
          --epochs "$EPOCHS" \
          --batch-size "$BATCH_SIZE" \
          --workers "$WORKERS"
        echo "[cached-exp1-lp] [$RUN_INDEX/$TOTAL_RUNS] DONE  initialization=$initialization model=$model dataset=$dataset mode=$mode"
      done
    done
  done
done
echo "[cached-exp1-lp] completed all $TOTAL_RUNS runs."
