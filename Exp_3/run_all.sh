#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
for branch in time spatial; do
    echo "[Exp_3] START evaluation_$branch"
    bash "$HERE/evaluation_$branch/run_all.sh" "$@"
    echo "[Exp_3] DONE  evaluation_$branch"
done
echo "[Exp_3] Both evaluation branches completed."
