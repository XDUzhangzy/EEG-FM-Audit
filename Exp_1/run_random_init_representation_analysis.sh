#!/usr/bin/env bash
# Three representation analyses; one frozen feature extraction per model/dataset.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODELS=(biot eegpt labram cbramod reve)
DATASETS=(Giga_SSVEP NEMAR_BigP3BCI BCI-IV-2a SEED-V Tsinghua-RSVP)
BATCH_SIZE=128
WORKERS=4
GPU=0
MODEL_SEED=42
EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODELS=("${2:?}"); shift 2;;
    --dataset) DATASETS=("${2:?}"); shift 2;;
    --gpu) GPU="${2:?}"; shift 2;;
    --batch-size) BATCH_SIZE="${2:?}"; shift 2;;
    --workers) WORKERS="${2:?}"; shift 2;;
    --model-seed) MODEL_SEED="${2:?}"; shift 2;;
    --l2-normalize|--no-l2-normalize|--variance-l2-normalize|--no-variance-l2-normalize)
      EXTRA+=("$1"); shift;;
    --help|-h)
      echo "Usage: bash run_random_init_representation_analysis.sh [--model MODEL] [--dataset DATASET] [--gpu 0] [--batch-size 128] [--workers 4] [--model-seed 42] [--no-l2-normalize] [--no-variance-l2-normalize]"
      exit 0;;
    *) echo "Unknown option: $1" >&2; exit 2;;
  esac
done
for dataset in "${DATASETS[@]}"; do
  for model in "${MODELS[@]}"; do
    CUDA_VISIBLE_DEVICES="$GPU" PYTHONUNBUFFERED=1 "$PYTHON_BIN" "$SCRIPT_DIR/evaluate_representations.py" \
      --model "$model" --dataset "$dataset" --batch-size "$BATCH_SIZE" --workers "$WORKERS" --initialization random_init --model-seed "$MODEL_SEED" "${EXTRA[@]}"
  done
done
