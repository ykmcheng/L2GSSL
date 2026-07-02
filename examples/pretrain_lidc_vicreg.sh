#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/path/to/LIDC-IDRI}"
RUN_ROOT="${RUN_ROOT:-./runs}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-./checkpoints}"
WANDB_MODE="${WANDB_MODE:-offline}"

export WANDB_MODE

python scripts/main_pretrain.py \
  --dataset LIDC \
  --model DinoV2ClassifierSlice \
  --data_root "${DATA_ROOT}" \
  --path_root_output "${RUN_ROOT}" \
  --checkpoint_dir "${CHECKPOINT_ROOT}" \
  --ssl_method vicreg \
  --fold "${FOLD:-0}" \
  --batch_size "${BATCH_SIZE:-2}" \
  --accum_steps "${ACCUM_STEPS:-8}" \
  --num_epochs "${NUM_EPOCHS:-100}" \
  --workers "${WORKERS:-4}" \
  --skip_knn
