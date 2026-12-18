#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
GPU="${GPU:-0}"
DATASETS=(Giga_SSVEP NEMAR_BigP3BCI BCI-IV-2a SEED-V Tsinghua-RSVP)
mapfile -t MODELS < <("$PYTHON_BIN" -c "import sys; sys.path.insert(0, '$HERE'); from mae_adapter import discover; print(*discover(), sep='\n')")
for model in "${MODELS[@]}"; do
  for dataset in "${DATASETS[@]}"; do
    echo "[reconstruction] model=$model dataset=$dataset"
    CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON_BIN" "$HERE/reconstruct.py" --source downstream --model "$model" --dataset "$dataset" "$@"
  done
  CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON_BIN" "$HERE/reconstruct.py" --source pretrain --model "$model" "$@"
done
