#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
GPUS=1; EPOCHS=500; WORKERS=4
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus) GPUS="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
case "$GPUS" in 1) DEVICES=0 ;; 2) DEVICES=2,3 ;; 4) DEVICES=0,1,2,3 ;; *) echo "Invalid GPU count" >&2; exit 2 ;; esac
DATASETS=(Giga_SSVEP NEMAR_BigP3BCI BCI-IV-2a SEED-V Tsinghua-RSVP)
for dataset in "${DATASETS[@]}"; do
  for mode in sub label; do
    echo "[lp] dataset=$dataset model=checkpoint_best mode=$mode"
    CUDA_VISIBLE_DEVICES="$DEVICES" PYTHONUNBUFFERED=1 "$PYTHON_BIN" "$HERE/run_lp.py" --dataset "$dataset" --model checkpoint_best --mode "$mode" --epochs "$EPOCHS" --batch-size "$((256 * GPUS))" --workers "$WORKERS"
  done
  echo "[analysis] dataset=$dataset model=checkpoint_best"
  CUDA_VISIBLE_DEVICES="$DEVICES" PYTHONUNBUFFERED=1 "$PYTHON_BIN" "$HERE/analyze.py" --dataset "$dataset" --model checkpoint_best --workers "$WORKERS"
done
