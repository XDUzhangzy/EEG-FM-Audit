#!/usr/bin/env bash
# Rebuild all downstream dataset manifests for every supported protocol.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

PROTOCOLS=(within_sub population cross_sub)
DATASETS=(BCI-IV-2a SEED-V Tsinghua-RSVP Giga_SSVEP NEMAR_BigP3BCI)
TOTAL_RUNS=$(( ${#PROTOCOLS[@]} * ${#DATASETS[@]} ))
RUN_INDEX=0
FAILURES=0

cd "$SCRIPT_DIR"
echo "[manifest] python=$PYTHON_BIN total_runs=$TOTAL_RUNS"
for protocol in "${PROTOCOLS[@]}"; do
  for dataset in "${DATASETS[@]}"; do
    RUN_INDEX=$((RUN_INDEX + 1))
    echo "[manifest] [$RUN_INDEX/$TOTAL_RUNS] START protocol=$protocol dataset=$dataset"
    if "$PYTHON_BIN" build_manifest.py --protocol "$protocol" --dataset "$dataset"; then
      echo "[manifest] [$RUN_INDEX/$TOTAL_RUNS] DONE  protocol=$protocol dataset=$dataset"
    else
      FAILURES=$((FAILURES + 1))
      echo "[manifest] FAILED protocol=$protocol dataset=$dataset" >&2
    fi
  done
done
echo "[manifest] attempted=$TOTAL_RUNS failed=$FAILURES"
if [[ "$FAILURES" -gt 0 ]]; then exit 1; fi
