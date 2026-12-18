#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
for branch in evaluation_Random_neg_CL_MoCo_007 evaluation_sub_conditioned_neg_CL; do
    echo "[Exp_5] START $branch"
    bash "$HERE/$branch/run_all.sh" "$@"
    echo "[Exp_5] DONE  $branch"
done
echo "[Exp_5] Both evaluation branches completed."
