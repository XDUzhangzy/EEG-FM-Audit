#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONFIG_PATH="${CONFIG_PATH:-${PROJECT_ROOT}/config/pretrain_mae.yaml}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
CUDA_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
OUTPUT_DIR_OVERRIDE=""
NCCL_IB_DISABLE_VALUE="${NCCL_IB_DISABLE_VALUE:-${NCCL_IB_DISABLE:-}}"
NCCL_P2P_DISABLE_VALUE="${NCCL_P2P_DISABLE_VALUE:-${NCCL_P2P_DISABLE:-}}"

ARGS=("$@")
for ((i=0; i<${#ARGS[@]}; i++)); do
  if [[ "${ARGS[$i]}" == "--output-dir" && $((i + 1)) -lt ${#ARGS[@]} ]]; then
    OUTPUT_DIR_OVERRIDE="${ARGS[$((i + 1))]}"
  fi
done

OUTPUT_DIR="$(
  CONFIG_PATH="${CONFIG_PATH}" OUTPUT_DIR_OVERRIDE="${OUTPUT_DIR_OVERRIDE}" "${PYTHON_BIN}" - <<'PY'
import os
from pathlib import Path
import yaml

override = os.environ.get("OUTPUT_DIR_OVERRIDE", "").strip()
if override:
    print(override)
    raise SystemExit(0)

with Path(os.environ["CONFIG_PATH"]).open("r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
print(cfg["train"]["output_dir"])
PY
)"

if [[ "${OUTPUT_DIR}" != /* ]]; then
  OUTPUT_DIR="${PROJECT_ROOT}/${OUTPUT_DIR}"
fi

mkdir -p "${OUTPUT_DIR}/logs"
RUN_TS="$(date +%Y%m%d_%H%M%S)"
LOG_PATH="${OUTPUT_DIR}/logs/pretrain_mae_4gpu_${RUN_TS}.log"

echo "Project root: ${PROJECT_ROOT}"
echo "Config: ${CONFIG_PATH}"
echo "Using CUDA_VISIBLE_DEVICES=${CUDA_DEVICES}"
echo "Using NPROC_PER_NODE=${NPROC_PER_NODE}"
echo "Using PYTHON_BIN=${PYTHON_BIN}"
if [[ -n "${NCCL_IB_DISABLE_VALUE}" ]]; then
  echo "Using NCCL_IB_DISABLE=${NCCL_IB_DISABLE_VALUE}"
fi
if [[ -n "${NCCL_P2P_DISABLE_VALUE}" ]]; then
  echo "Using NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE_VALUE}"
fi
echo "Logging to ${LOG_PATH}"

ENV_VARS=(
  "CUDA_VISIBLE_DEVICES=${CUDA_DEVICES}"
  "PYTHONUNBUFFERED=1"
)
if [[ -n "${NCCL_IB_DISABLE_VALUE}" ]]; then
  ENV_VARS+=("NCCL_IB_DISABLE=${NCCL_IB_DISABLE_VALUE}")
fi
if [[ -n "${NCCL_P2P_DISABLE_VALUE}" ]]; then
  ENV_VARS+=("NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE_VALUE}")
fi

env "${ENV_VARS[@]}" "${PYTHON_BIN}" -m torch.distributed.run \
  --nproc_per_node="${NPROC_PER_NODE}" \
  "${PROJECT_ROOT}/pretrain_main.py" \
  --config "${CONFIG_PATH}" \
  --distributed \
  "$@" 2>&1 | tee "${LOG_PATH}"
