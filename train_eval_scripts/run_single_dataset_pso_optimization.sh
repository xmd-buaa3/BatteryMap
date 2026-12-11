#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

MODEL="${MODEL:-MLP}"
DATASET="${DATASET:-HUST}"
GPU="${GPU:-0}"
N_SELECTED="${N_SELECTED:-20}"
OUTPUT_DIR="${OUTPUT_DIR:-./hyperparam_results/single_dataset/${MODEL}/${DATASET}}"

CMD=(python run.py hyperopt --method pso --model "$MODEL" --dataset "$DATASET"
  --feature_type extracted_features --task_type early_prediction
  --root_path "${ROOT_PATH:-datasets/trackfs/liion/${DATASET}}" --n_selected "$N_SELECTED"
  --n_particles "${N_PARTICLES:-20}" --n_iterations "${N_ITERATIONS:-30}"
  --train_epochs "${TRAIN_EPOCHS:-100}" --patience "${PATIENCE:-5}"
  --gpu "$GPU" --output_dir "$OUTPUT_DIR")
printf 'Command:'; printf ' %q' "${CMD[@]}"; printf '\n'
[[ "${DRY_RUN:-0}" == 1 ]] || "${CMD[@]}"
