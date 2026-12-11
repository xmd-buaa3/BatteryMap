#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
args=("$@")
[[ "${DRY_RUN:-0}" == "1" ]] && args+=(--dry-run)

exec "$PYTHON_BIN" scripts/run_adaptation_full.py "${args[@]}"
