#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

MODEL="${MODEL:-MLP}"
read -r -a GPUS <<< "${GPUS:-0 1 2 3}"
CMD=(python run.py multi-dataset-opt --method pso --model "$MODEL"
  --feature_type extracted_features --task_type early_prediction
  --root_path "${ROOT_PATH:-datasets/trackfs/liion}" --n_selected "${N_SELECTED:-20}"
  --n_particles "${N_PARTICLES:-20}" --n_iterations "${N_ITERATIONS:-30}"
  --train_epochs "${TRAIN_EPOCHS:-100}" --patience "${PATIENCE:-5}"
  --gpus "${GPUS[@]}" --max_workers_per_gpu "${MAX_WORKERS_PER_GPU:-4}"
  --output_dir "${OUTPUT_DIR:-./hyperparam_results/multi_dataset/${MODEL}}")
if [[ -n "${DATASETS:-}" ]]; then read -r -a DATASET_LIST <<< "$DATASETS"; CMD+=(--datasets "${DATASET_LIST[@]}"); fi
printf 'Command:'; printf ' %q' "${CMD[@]}"; printf '\n'
[[ "${DRY_RUN:-0}" == 1 ]] || "${CMD[@]}"
