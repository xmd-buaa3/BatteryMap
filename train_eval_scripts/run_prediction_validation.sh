#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-}"
[[ "$MODE" == curves || "$MODE" == features ]] || { echo "Usage: $0 curves|features" >&2; exit 2; }
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON_BIN="${PYTHON_BIN:-python}"
GPU="${GPU:-0}"
DRY_RUN="${DRY_RUN:-0}"
if [[ "$MODE" == features ]]; then
  DEFAULT_MODELS="DLinear MLP Transformer Autoformer iTransformer PatchTST TimeBridge IC2ML BatteryMFormer CNN MICN GRU LSTM"
else
  DEFAULT_MODELS="CPMLP CPTransformer CPGRU CPBiGRU CPLSTM CPBiLSTM DLinear MLP Autoformer iTransformer PatchTST TimeBridge IC2ML BatteryMFormer CNN MICN"
fi
MODELS_STR="${MODELS:-$DEFAULT_MODELS}"
REPEATS="${REPEATS:-3}"
FEATURE_N_CONFIG="${FEATURE_N_CONFIG:-configs/features_best_n_selected.json}"
HPARAMS_DIR="${HPARAMS_DIR:-configs}"
TIMESTAMP="${TIMESTAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-./results/${MODE}_validation/${TIMESTAMP}}"
mkdir -p "$RUN_ROOT/results" "$RUN_ROOT/checkpoints" "$RUN_ROOT/logs"
read -r -a MODELS <<< "$MODELS_STR"

LIION=(CALCE HNEI HUST ISU_ILCC MATR MICH MICH_EXP RWTH SNL Stanford Tongji XJTU)
NONLIION=(CALB CALB42 CALB2024 NAion NAion42 NAion2024 ZN-coin ZN-coin42 ZN-coin2024)
SEEDS=(2021 42 2024 2021 42 2024 2021 42 2024)
DATA_GROUPS=(calb calb calb naion naion naion znion znion znion)

feature_n_selected() {
  "$PYTHON_BIN" - "$FEATURE_N_CONFIG" "$1" "$2" <<'PY'
import json
import sys

path, model, group = sys.argv[1:]
try:
    with open(path, encoding="utf-8") as stream:
        value = json.load(stream)[model][group]
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("must be a positive integer")
except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
    raise SystemExit(f"Invalid features n_selected for {model}/{group} in {path}: {error}")
print(value)
PY
}

model_config() {
  printf '%s/%s_best_hparams.json' "$HPARAMS_DIR" "$1"
}

model_args() {
  "$PYTHON_BIN" - "$(model_config "$1")" "$2" "$3" "$MODE" <<'PY'
import json
import sys

path, dataset, group, mode = sys.argv[1:]
FALLBACKS = {
    "calb": "CALB2024",
    "naion": "NAion2024",
    "znion": "ZN-coin2024",
    "liion_mix": "MATR",
}
INT_KEYS = {
    "batch_size", "d_model", "d_ff", "e_layers", "d_layers", "lstm_layers",
    "n_heads", "seq_len", "pred_len", "label_len", "factor", "enc_in",
    "dec_in", "c_out", "early_cycle_threshold", "charge_discharge_length",
    "train_epochs", "patience", "moving_avg", "patch_len", "stride",
    "e_layers2", "d_ffs", "k_dim", "d_llm", "kernel_size", "cnn_channels",
    "num_query", "num_slots", "top_k", "num_segments", "context", "horizon",
}
SKIP_KEYS = {"score", "n_selected", "n_selected_single"}

try:
    with open(path, encoding="utf-8") as stream:
        raw = json.load(stream)
    if not isinstance(raw, dict):
        raise ValueError("config must be a JSON object")
except (OSError, json.JSONDecodeError, ValueError) as error:
    raise SystemExit(f"Invalid hyperparameter config {path}: {error}")

if raw and all(isinstance(v, dict) for v in raw.values()):
    fallback = FALLBACKS.get(group)
    if dataset in raw:
        config = dict(raw[dataset])
    elif fallback and fallback in raw:
        config = dict(raw[fallback])
    else:
        raise SystemExit(
            f"Config {path} has no entry for dataset={dataset!r} or fallback={fallback!r}"
        )
else:
    config = dict(raw)

defaults = {
    "seq_len": 1,
    "pred_len": 5000,
    "early_cycle_threshold": 100,
    "charge_discharge_length": 300,
    "train_epochs": 100,
    "patience": 5,
}
if mode == "curves":
    defaults.update({
        "features": "MS",
        "label_len": 50,
        "factor": 3,
        "enc_in": 3,
        "dec_in": 1,
        "c_out": 1,
        "loss": "MSE",
        "lradj": "constant",
    })
for k, v in defaults.items():
    config.setdefault(k, v)

parts = []
for key, value in config.items():
    if key in SKIP_KEYS:
        continue
    if key == "weight_decay":
        key = "wd"
    if key in INT_KEYS and isinstance(value, float) and value.is_integer():
        value = int(value)
    parts.extend([f"--{key}", str(value)])
print("\0".join(parts) + "\0")
PY
}

run_one() {
  local model="$1" dataset="$2" group="$3" root="$4" seed="$5" repeat="$6" feature_type="$7" n_selected="$8"
  local id="${MODE}_${model}_${dataset}_s${seed}_r${repeat}"
  [[ "$MODE" == features ]] && id="${id}_n${n_selected}"
  mapfile -d '' -t MODEL_ARGS < <(model_args "$model" "$dataset" "$group")
  CMD=("$PYTHON_BIN" run_main.py --model "$model" --dataset "$dataset" --data Dataset_original --task_type early_prediction --feature_type "$feature_type" --root_path "$root" --seed "$seed" --is_training 1 --batch_type "$id" --model_comment "$id" --results_root "$RUN_ROOT/results" --checkpoints "$RUN_ROOT/checkpoints/$id" "${MODEL_ARGS[@]}")
  [[ "$MODE" == features ]] && CMD+=(--n_selected "$n_selected")
  printf 'Command:'; printf ' %q' "${CMD[@]}"; printf '\n'
  [[ "$DRY_RUN" == 1 ]] || CUDA_VISIBLE_DEVICES="$GPU" WANDB_MODE=disabled "${CMD[@]}" >"$RUN_ROOT/logs/$id.log" 2>&1
}

run_matrix() {
  local model="$1" repeat dataset index n_selected=-1 feature_type=curve
  [[ "$MODE" == features ]] && feature_type=extracted_features
  for dataset in "${LIION[@]}"; do
    [[ "$MODE" == features ]] && n_selected="$(feature_n_selected "$model" liion)"
    for ((repeat=1; repeat<=REPEATS; repeat++)); do
      root="${BATTERY_DATA_ROOT:-datasets}"; [[ "$MODE" == features ]] && root="datasets/trackfs/liion/$dataset"
      run_one "$model" "$dataset" liion "$root" 2021 "$repeat" "$feature_type" "$n_selected"
    done
  done
  for index in "${!NONLIION[@]}"; do
    dataset="${NONLIION[$index]}"
    [[ "$MODE" == features ]] && n_selected="$(feature_n_selected "$model" "${DATA_GROUPS[$index]}")"
    for ((repeat=1; repeat<=REPEATS; repeat++)); do
      root="${BATTERY_DATA_ROOT:-datasets}"; [[ "$MODE" == features ]] && root="datasets/trackfs/${DATA_GROUPS[$index]}/${SEEDS[$index]}"
      run_one "$model" "$dataset" "${DATA_GROUPS[$index]}" "$root" "${SEEDS[$index]}" "$repeat" "$feature_type" "$n_selected"
    done
  done
  if [[ "$MODE" == curves ]]; then
    for ((repeat=1; repeat<=REPEATS; repeat++)); do run_one "$model" MIX_large liion_mix "${BATTERY_DATA_ROOT:-datasets}" 2021 "$repeat" curve -1; done
  fi
}

for model in "${MODELS[@]}"; do
  run_matrix "$model"
done
