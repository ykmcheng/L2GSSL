#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/path/to/LIDC-IDRI}"
RUN_ROOT="${RUN_ROOT:-./runs}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./results}"
RUN_FOLDER="${RUN_FOLDER:-LIDC/DinoV2ClassifierSlice_transformer_linear_example}"

python scripts/main_predict.py \
  --run_dir "${RUN_ROOT}" \
  --run_folder "${RUN_FOLDER}" \
  --output_dir "${OUTPUT_ROOT}" \
  --data_root "${DATA_ROOT}" \
  --split "${SPLIT:-test}" \
  --fold "${FOLD:-0}"
