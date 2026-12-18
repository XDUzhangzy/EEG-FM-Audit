#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
GPUS=1; EPOCHS=500; BATCH_SIZE=""; WORKERS=4; DRY_RUN=0
SEEDS=(0 1 2 3 4)
DATASETS=(Giga_SSVEP NEMAR_BigP3BCI BCI-IV-2a SEED-V Tsinghua-RSVP)
EVALUATIONS=(); FILTER_MODEL=""; FILTER_EVAL=""
case "$(basename "$ROOT")" in
  Exp_2|Exp_4) EVALUATIONS=(evaluation);;
  Exp_3) EVALUATIONS=(evaluation_spatial evaluation_time);;
  Exp_5) EVALUATIONS=(evaluation_Random_neg_CL_MoCo_007 evaluation_sub_conditioned_neg_CL);;
  *) echo "Unsupported experiment directory: $ROOT" >&2; exit 2;;
esac
while [[ $# -gt 0 ]]; do
 case "$1" in
  --gpus) GPUS="${2:?}"; shift 2;; --epochs) EPOCHS="${2:?}"; shift 2;;
  --batch-size) BATCH_SIZE="${2:?}"; shift 2;; --workers) WORKERS="${2:?}"; shift 2;;
  --dataset) DATASETS=("${2:?}"); shift 2;; --model) FILTER_MODEL="${2:?}"; shift 2;;
  --evaluation) FILTER_EVAL="${2:?}"; shift 2;; --dry-run) DRY_RUN=1; shift;;
  --help|-h) echo 'Usage: bash run_lp_statistics.sh [--gpus 1|2|4] [--epochs N] [--batch-size N] [--workers N] [--dataset NAME] [--model NAME] [--evaluation NAME] [--dry-run]'; exit 0;;
  *) echo "Unknown option: $1" >&2; exit 2;;
 esac
done
case "$GPUS" in 1) DEVICES=0;; 2) DEVICES=2,3;; 4) DEVICES=0,1,2,3;; *) echo 'Invalid GPU count' >&2; exit 2;; esac
[[ -n "$BATCH_SIZE" ]] || BATCH_SIZE=$((256 * GPUS))
# A completed run must have a checkpoint and a final, numeric test BA.
run_status() {
  if [[ -s "$prefix.pt" ]] && awk '/^Test metrics / {test=1; next} test && /^ba: *[-+0-9.eE]+[[:space:]]*$/ {ok=1} END {exit !ok}' "$prefix.log" 2>/dev/null; then
    echo "[SKIP completed] $prefix"
    return 1
  fi
  if [[ -e "$prefix.log" || -e "$prefix.pt" ]]; then
    if (( DRY_RUN )); then
      echo "[RETRY incomplete, dry-run] $prefix"
    else
      local archive="$prefix.incomplete.$(date +%Y%m%d_%H%M%S).$$"
      mkdir -p "$archive"
      [[ ! -e "$prefix.log" ]] || mv -- "$prefix.log" "$archive/"
      [[ ! -e "$prefix.pt" ]] || mv -- "$prefix.pt" "$archive/"
      echo "[RETRY incomplete] Previous files saved in $archive"
    fi
  else
    echo "[RUN pending] $prefix"
  fi
  return 0
}
index=0
for evaluation in "${EVALUATIONS[@]}"; do
 [[ -z "$FILTER_EVAL" || "$FILTER_EVAL" == "$evaluation" ]] || continue
 case "$evaluation" in
  evaluation_spatial) checkpoint_root="$ROOT/MAE_spatial/outputs";;
  evaluation_time) checkpoint_root="$ROOT/MAE_time/outputs";;
  evaluation_Random_neg_CL_MoCo_007|evaluation_sub_conditioned_neg_CL) checkpoint_root="";;
  *) checkpoint_root="$ROOT/MAE/outputs";;
 esac
 MODELS=()
 if [[ -n "$checkpoint_root" ]]; then
  folders=("$checkpoint_root"/ratio_*_pretrain)
  if [[ "$ROOT" == */Exp_2 ]]; then folders+=("$ROOT"/MAE/checkpoints/ratio_*_pretrain); fi
  for folder in "${folders[@]}"; do
   [[ -d "$folder" ]] || continue
   if compgen -G "$folder/checkpoint_best_epoch_*.pth" > /dev/null || [[ -f "$folder/checkpoint_last.pth" ]]; then
    model="$(basename "$folder")"; model="${model%_pretrain}"
    [[ " ${MODELS[*]} " == *" $model "* ]] || MODELS+=("$model")
   fi
  done
  if [[ "$ROOT" == */Exp_2 || "$ROOT" == */Exp_4 ]]; then MODELS+=(random_init); fi
 else MODELS=(checkpoint_best); fi
 [[ ${#MODELS[@]} -gt 0 ]] || { echo "No checkpoints for $evaluation" >&2; exit 1; }
 for seed in "${SEEDS[@]}"; do for dataset in "${DATASETS[@]}"; do for model in "${MODELS[@]}"; do
  [[ -z "$FILTER_MODEL" || "$model" == "$FILTER_MODEL" ]] || continue
  for mode in sub label; do
   index=$((index+1)); directory=LinearProbe; [[ "$model" != random_init ]] || directory=RandomInit
   prefix="$ROOT/Result_Statistics/seed_$seed/$evaluation/$directory/${model}_${dataset}_${mode}"
   echo "[$index] seed=$seed evaluation=$evaluation model=$model dataset=$dataset mode=$mode output=$prefix"
   run_status || continue
   (( DRY_RUN == 0 )) || continue
   CUDA_VISIBLE_DEVICES="$DEVICES" PYTHONUNBUFFERED=1 "$PYTHON_BIN" "$ROOT/statistics_lp_runner.py" --evaluation "$evaluation" --model "$model" --dataset "$dataset" --mode "$mode" --seed "$seed" --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --workers "$WORKERS"
  done
 done; done; done
done
[[ $index -gt 0 ]] || { echo 'No matching runs' >&2; exit 2; }
echo "Scheduled $index runs."
