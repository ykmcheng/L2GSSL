#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/path/to/LIDC-IDRI}"
RUN_ROOT="${RUN_ROOT:-./runs}"
WANDB_MODE="${WANDB_MODE:-offline}"

export WANDB_MODE

python hybrid_vit/hybrid_ViT_pretrain.py \
  --data_root "${DATA_ROOT}" \
  --path_root_output "${RUN_ROOT}" \
  --ssl_method "${SSL_METHOD:-vicreg}" \
  --fold "${FOLD:-0}" \
  --batch_size "${BATCH_SIZE:-1}" \
  --accum_steps "${ACCUM_STEPS:-8}" \
  --num_epochs "${NUM_EPOCHS:-100}" \
  --knn_eval_interval "${KNN_EVAL_INTERVAL:-20}"
