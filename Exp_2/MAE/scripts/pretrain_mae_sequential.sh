#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONFIG_PATH="${CONFIG_PATH:-${PROJECT_ROOT}/config/pretrain_mae.yaml}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
CUDA_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
OUTPUT_ROOT="${PROJECT_ROOT}/outputs"

for ratio in 0.9 0.7 0.5 0.3 0.1 0.8 0.6 0.4 0.2 0.95 0.96 0.97 0.98 0.99 0.995; do
  RUN_DIR="${OUTPUT_ROOT}/ratio_${ratio}_pretrain"
  echo "[Run] mask_ratio=${ratio} output_dir=${RUN_DIR} devices=${CUDA_DEVICES} nproc=${NPROC_PER_NODE}"
  if [[ "${NPROC_PER_NODE}" -eq 1 ]]; then
    CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" PYTHONUNBUFFERED=1 \
      "${PYTHON_BIN}" -u "${PROJECT_ROOT}/pretrain_main.py" \
      --config "${CONFIG_PATH}" --output-dir "${RUN_DIR}" --mask-ratio "${ratio}" --save-last-only --no-distributed
  else
    CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" PYTHONUNBUFFERED=1 \
      "${PYTHON_BIN}" -m torch.distributed.run --nproc_per_node="${NPROC_PER_NODE}" \
      "${PROJECT_ROOT}/pretrain_main.py" \
      --config "${CONFIG_PATH}" --output-dir "${RUN_DIR}" --mask-ratio "${ratio}" --save-last-only --distributed
  fi
done
