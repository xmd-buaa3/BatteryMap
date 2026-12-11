#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON_BIN="${PYTHON_BIN:-python}"

LIION=(CALCE HNEI HUST ISU_ILCC MATR MICH MICH_EXP RWTH SNL Stanford Tongji XJTU)
for output in "${LIION[@]}"; do
  source="$output"; [[ "$output" == ISU_ILCC ]] && source=ISU-ILCC
  "$PYTHON_BIN" run_feature_selection.py --dataset_id "$source" \
    --split_dataset_id "$output" --output_dataset_id "$output" --selector_method trackfs \
    --output_dir datasets/trackfs/liion \
    --report_dir results/feature_reports/trackfs/liion
done

run_seeded() {
  local source="$1" split="$2" output="$3" group="$4"
  "$PYTHON_BIN" run_feature_selection.py --dataset_id "$source" \
    --split_dataset_id "$split" --output_dataset_id "$output" \
    --selector_method trackfs \
    --output_dir "datasets/trackfs/$group" \
    --report_dir "results/feature_reports/trackfs/$group"
}

run_seeded CALB CALB 2021 calb
run_seeded CALB CALB_42 42 calb
run_seeded CALB CALB_2024 2024 calb
run_seeded Na NAion_2021 2021 naion
run_seeded Na NAion_42 42 naion
run_seeded Na NAion_2024 2024 naion
run_seeded ZN-coin ZN-coin 2021 znion
run_seeded ZN-coin ZN_42 42 znion
run_seeded ZN-coin ZN_2024 2024 znion
