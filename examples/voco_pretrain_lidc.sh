#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/path/to/LIDC-IDRI}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-./checkpoints/voco_nodule_lidc}"

python scripts/main_voco.py \
  --data_root "${DATA_ROOT}" \
  --checkpoint_dir "${CHECKPOINT_ROOT}" \
  --fold "${FOLD:-0}" \
  --batch_size "${BATCH_SIZE:-2}" \
  --workers "${WORKERS:-4}" \
  --max_steps "${MAX_STEPS:-250000}" \
  --save_interval "${SAVE_INTERVAL:-1000}"
